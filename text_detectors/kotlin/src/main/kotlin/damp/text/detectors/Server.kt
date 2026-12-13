package damp.text.detectors

import com.sun.net.httpserver.HttpExchange
import com.sun.net.httpserver.HttpServer
import java.io.File
import java.net.InetSocketAddress
import java.net.URLDecoder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

// Сервер страницы text_detectors/detectors-encoding-27.html: страница — только рисунок и поле ввода, всё остальное —
// здесь: символы и их биты, окна позиции и их наборы букв, какие буквы окна показывать, память (обучение — потоковое,
// проходами), поиск без таблицы и ответ двух памятей в одном виде.
//
//   java -jar build/libs/text-detectors.jar serve [--port 8780] [--page <страница.html>] [--book <книга.txt>]
//
// Запросы (ответы — JSON, кроме /api/book):
//   GET  /                      — страница
//   GET  /api/book              — «Война и мир» строками, как normalise() (текст по умолчанию)
//   POST /api/text?k=2&widths=auto|1+3+5&normalise=0|1[&merge=80]   (тело — текст UTF-8; merge=0 — как версия 26)
//        → {version, n, symbols, bits (бит символа), widths, groups, text (если normalise)}; обучение — в фоне
//   GET  /api/status?version=v  → {version, state: building|ready|error, stage, stats}
//   GET  /api/view?version=v&pos=i&half=h
//        → {version, pos, windows: [{side, level, name, start, end, width, live, duplicateOf?, letters, counts, hidden}],
//           lit: [[символ, окон]], answer: {results, nodes, checks} | null (память ещё строится)}

private const val BITS = 256
private const val SET_ID = 1 shl 29

/** Текст, его окна, биты символов и память — одна «версия» текста на сервере. */
private class Session(val version: Int, val t: Text, val widths: IntArray, val k: Int, val merge: Int) {
    val ranges = rangesOf(widths)
    val groups: List<String> = (0..2).flatMap { side -> widths.map { "LCR"[side] + it.toString() } }
    /** Бит символа — как symbolBit страницы: хеш ключа «symbol/0/символ», занятый — следующий свободный. */
    val bits: IntArray
    val bitSymbols = LinkedHashMap<Int, Int>()

    init {
        bits = IntArray(t.alphabet)
        for (c in 0 until t.alphabet) {
            var bit = floor(unsigned(hash32("symbol/0/" + t.symbols[c])).toDouble() / TWO32 * BITS).toInt()
            if (bitSymbols.size < BITS) while (bitSymbols.containsKey(bit)) bit = (bit + 1) % BITS
            bits[c] = bit
            if (!bitSymbols.containsKey(bit)) bitSymbols[bit] = c
        }
    }

    @Volatile var state = "building"
    @Volatile var stage = "обучение"
    @Volatile var stats: Map<String, Any?>? = null
    @Volatile var memory: DetectorsMemory? = null

    fun build() {
        if (t.n == 0) { state = "ready"; return }
        try {
            val m = DetectorsMemory()
            stage = "обучение"
            val built = m.build(t.text.copyOf(), t.symbols, ranges, k, merge = merge)
            memory = m; stats = built; state = "ready"; stage = ""
        } catch (e: Throwable) {
            state = "error"; stage = e.toString()
        }
    }

    /** Показывать ли букву окна: повтор буквы бит не зажигает — показано вхождение, ближайшее к позиции (при равном — левое). */
    private fun shown(c: Int, k: Int, p: Int, s: Int, e: Int): Boolean {
        val d = abs(k - p)
        if (d == 0) return true
        if (t.countIn(c, max(s, p - d + 1), min(e, p + d)) > 0) return false
        return !(k > p && p - d >= s && t.text[p - d] == c)
    }

    fun view(pos: Int, half: Int): Map<String, Any?> {
        val windows = windowsAt(t, widths, ranges, pos)
        val lo = pos - half
        val hi = pos + half + 1
        val out = ArrayList<Map<String, Any?>>()
        val lastLive = arrayOfNulls<String>(3)
        val lit = LinkedHashMap<Int, Int>()
        for ((j, w) in windows.withIndex()) {
            val name = groups[j]
            val r = ranges[j]
            val item = linkedMapOf<String, Any?>("side" to w.side, "level" to w.level, "name" to name, "start" to w.start, "end" to w.end,
                "width" to r[1] - r[0] + 1, "live" to w.live)
            if (!w.live) item["duplicateOf"] = lastLive[w.side]
            else {
                lastLive[w.side] = name
                val letters = w.letters!!
                item["letters"] = letters
                item["counts"] = IntArray(letters.size) { t.countIn(letters[it], w.start, w.end) }
                val hidden = IntList()
                for (k in max(w.start, lo) until min(w.end, hi)) if (k != pos && !shown(t.text[k], k, pos, w.start, w.end)) hidden.add(k)
                item["hidden"] = hidden.toIntArray()
                for (c in letters) lit[c] = (lit[c] ?: 0) + 1
            }
            out.add(item)
        }
        val m = memory
        val answer = if (m != null && state == "ready") merged(queryAt(m, t, widths, ranges, pos, windows), windows) else null
        return linkedMapOf("version" to version, "pos" to pos, "windows" to out, "lit" to lit.map { listOf(it.key, it.value) }, "answer" to answer)
    }

    /** Ответ двух памятей — в один (как mergeAnswer страницы 26): у окна шире порога наборов — узел набора (номер + SET_ID). */
    private fun merged(a: DetectorsAnswer, windows: List<Window>): Map<String, Any?> {
        val chunks = a.json()
        @Suppress("UNCHECKED_CAST")
        val chunkResults = chunks["results"] as List<List<Map<String, Any?>>>
        val sets = a.sets
        if (sets == null) return linkedMapOf("results" to chunkResults, "nodes" to a.chunks.nodes, "checks" to a.checks)
        val results = (0..2).map { side ->
            var k = 0
            windows.filter { it.live && it.side == side }.mapIndexed { idx, w ->
                if (widths[w.level] < DetectorsMemory.SETS_FROM) chunkResults[side][idx]
                else {
                    val r = sets.results[side][k++]
                    val m = r.json().toMutableMap()
                    if (r.id >= 0) m["id"] = SET_ID + r.id
                    m
                }
            }
        }
        val setNodes = sets.nodes.map { x ->
            val lower = x["lower"] as Int
            val letters = x["letters"] as IntArray
            LinkedHashMap(x).apply {
                put("id", SET_ID + (x["id"] as Int)); put("parts", if (lower >= 0) intArrayOf(SET_ID + lower) else IntArray(0))
                put("chunk", null); put("length", letters.size); put("set", true)
            }
        }
        val byId = setNodes.associateBy { it["id"] as Int }
        for (x in setNodes) {
            val parts = x["parts"] as IntArray
            val base = if (parts.isNotEmpty()) (byId[parts[0]]?.get("letters") as IntArray?)?.toHashSet() ?: emptySet() else emptySet()
            x["own"] = (x["letters"] as IntArray).filter { it !in base }.toIntArray()
        }
        return linkedMapOf("results" to results, "nodes" to a.chunks.nodes + setNodes, "checks" to a.checks)
    }
}

fun serve(port: Int, page: File, book: File) {
    val versions = AtomicInteger(0)
    val current = java.util.concurrent.atomic.AtomicReference<Session?>(null)
    val builder = Executors.newSingleThreadExecutor { r -> Thread(r, "обучение").apply { isDaemon = true } }
    val server = HttpServer.create(InetSocketAddress("127.0.0.1", port), 0)
    server.executor = Executors.newFixedThreadPool(4)

    fun query(ex: HttpExchange): Map<String, String> = (ex.requestURI.rawQuery ?: "").split('&').filter { it.isNotEmpty() }.associate {
        val i = it.indexOf('=')
        if (i < 0) URLDecoder.decode(it, "UTF-8") to "" else URLDecoder.decode(it.substring(0, i), "UTF-8") to URLDecoder.decode(it.substring(i + 1), "UTF-8")
    }
    fun send(ex: HttpExchange, code: Int, body: ByteArray, type: String) {
        ex.responseHeaders.add("Content-Type", type)
        ex.responseHeaders.add("Cache-Control", "no-store")
        ex.sendResponseHeaders(code, body.size.toLong())
        ex.responseBody.use { it.write(body) }
    }
    fun json(ex: HttpExchange, value: Any?, code: Int = 200) = send(ex, code, Json.string(value).toByteArray(Charsets.UTF_8), "application/json; charset=utf-8")
    fun handle(path: String, f: (HttpExchange) -> Unit) = server.createContext(path) { ex ->
        try { f(ex) } catch (e: Throwable) { json(ex, linkedMapOf("error" to e.toString()), 500) } finally { ex.close() }
    }

    handle("/") { ex ->
        if (ex.requestURI.path != "/") { json(ex, linkedMapOf("error" to "нет такого пути"), 404); return@handle }
        send(ex, 200, page.readBytes(), "text/html; charset=utf-8")
    }
    handle("/api/book") { ex ->
        if (!book.exists()) { json(ex, linkedMapOf("error" to "нет книги ${book.path}"), 404); return@handle }
        send(ex, 200, normalise(book.readText(Charsets.UTF_8)).toByteArray(Charsets.UTF_8), "text/plain; charset=utf-8")
    }
    handle("/api/text") { ex ->
        val q = query(ex)
        var value = ex.requestBody.readBytes().toString(Charsets.UTF_8)
        val normalised = q["normalise"] == "1"
        if (normalised) value = normalise(value)
        val k = (q["k"] ?: "2").toIntOrNull()?.takeIf { it >= 2 } ?: run { json(ex, linkedMapOf("error" to "k — целое от 2"), 400); return@handle }
        val t = Text(value)
        val spec = q["widths"] ?: "auto"
        val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec)
            ?: run { json(ex, linkedMapOf("error" to "ширины — положительные нечётные через пробел"), 400); return@handle }
        val merge = (q["merge"] ?: "80").toIntOrNull() ?: 80  // 0 — без ссылок на близкие (как версия 26), для сверки
        val s = Session(versions.incrementAndGet(), t, widths, k, merge)
        current.set(s)
        builder.submit { if (current.get() === s) s.build() }  // пока ждал очереди, пришёл новый текст — этот уже не нужен
        json(ex, linkedMapOf(
            "version" to s.version, "n" to t.n, "symbols" to t.symbols, "bits" to s.bits, "widths" to widths, "groups" to s.groups,
            "text" to (if (normalised) value else null),
        ))
    }
    handle("/api/status") { ex ->
        val s = current.get()
        if (s == null || query(ex)["version"]?.toIntOrNull() != s.version) { json(ex, linkedMapOf("state" to "stale", "version" to s?.version)); return@handle }
        json(ex, linkedMapOf("version" to s.version, "state" to s.state, "stage" to s.stage, "stats" to s.stats))
    }
    handle("/api/view") { ex ->
        val q = query(ex)
        val s = current.get()
        if (s == null || q["version"]?.toIntOrNull() != s.version) { json(ex, linkedMapOf("state" to "stale", "version" to s?.version)); return@handle }
        val pos = (q["pos"] ?: "0").toInt().coerceIn(0, max(0, s.t.n - 1))
        val half = (q["half"] ?: "10").toInt().coerceIn(1, 1000)
        json(ex, if (s.t.n == 0) linkedMapOf("version" to s.version, "pos" to 0, "windows" to emptyList<Any>(), "lit" to emptyList<Any>(), "answer" to null)
            else s.view(pos, half))
    }
    server.start()
    System.err.println("страница: http://127.0.0.1:$port/  (страница ${page.path}, книга ${book.path})")
}
