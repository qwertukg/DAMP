package damp.text.detectors

import java.io.File
import kotlin.math.max
import kotlin.system.exitProcess

// Команды (java -jar build/libs/text-detectors.jar <команда> …):
//   report  --file <текст> [--normalise] [--from a --to b] [--widths auto|"1 5 17"] [--k 2] [--tau x] [--near n]
//           [--positions 40] [--keep-classes] [--dump] --out <отчёт.json>
//           память и ответы на позиции — для сверки с JavaScript (text_detectors/kotlin/compare/js_report.js, те же ключи)
//   eval    --book <книга> [--places 300] [--D 32] [--R 5000] [--tau x] [--near n] [--compact] [--plain] [--k 2] [--budget N] [--merge 1|2] --out <замер.json>
//           --merge — опыт «ссылки вместо близких узлов» (1 — отличие в одну букву, 2 — совпадает ≥ 90 % букв, 3 — ≥ 75 %, 80 / 85 — ≥ 80 / 85 %)
//   growth  --book <книга> [--merge 1|2] — узлы на символ на 1/8, 1/4, 1/2 и всей книге; согласие поиска с обучением
//   classes-check --file <текст> [--normalise] [--from a --to b] [--widths …] [--k 2] [--merge 80] [--positions 300] --out <итог.json>
//           согласие поиска с обучением: класс окна L при поиске = класс при обучении
//   speed-check --file <текст> [--normalise] [--from a --to b] [--widths …] [--k 2] [--merge 80] [--positions 100] --out <итог.json>
//           быстрое обучение (несколько потоков, близкие — по таблице, наборы одновременно) = прямое: числа, массивы, классы, ответы
//   lazy-check --file <текст> [--normalise] [--from a --to b] [--widths …] [--k 2] [--merge 80] [--positions 100] --out <итог.json>
//           ленивые классы окон поиска (только нужные ответу) = расчёт всех окон контекста: ответы мест те же; время на место
//   serve   [--port 8780] [--page <страница.html>] [--book <книга.txt>]
//           сервер страницы detectors-encoding-27.html (страница — только рисунок; расчёты — здесь, см. Server.kt)
//           нечёткий поиск места (как text_detectors/tools/search_eval.js, вид combo)
//   profile --book <книга> [--k 2] [--from a --to b] [--runs 3]
//           время обучения (куски и наборы), узлы, память
//   encode  --in <текст или -> [--normalise] --out <имя>
//           текст → файл номеров <имя>.ids + <имя>.json (потоком; для потокового обучения)
//   train   --ids <имя> [--widths auto|…] [--k 2] [--tau x] [--near n] [--threads 10] [--block 65536] [--store <папка> [--sieve 26]] [--budget N]
//           потоковое обучение по файлу номеров: куски — проходами по слоям в несколько потоков, наборы — одним проходом
//   stream-check --file <текст> [--normalise] [--from a --to b] [--widths …] [--k 2] [--tau x] [--near n] [--threads 10] [--store] [--sieve 26] [--budget N]
//           [--block 65536] [--positions 100] --out <итог.json>
//           сверка: потоковое обучение (через файл номеров) = обычное — числа, массивы обеих памятей, ответы; с --normalise
//           без куска — ещё и файл номеров из исходного текста = normalise() всего текста
//   compact-check --file <текст> [--normalise] [--from a --to b] [--widths …] [--k 2] [--tau x] [--near n] [--positions 200]
//           --out <итог.json>
//           сверка: сжатая без потерь память кусков = обычная — каждый узел (слой, C, части, used) и ответы (номера — прежние);
//           объём и время ответа обеих
// --from / --to — куски текста по кодовым точкам; --normalise — строчные буквы, пробельные знаки подряд — один пробел.

private fun usage(): Nothing {
    System.err.println("команды: report, eval, profile — см. начало Main.kt")
    exitProcess(2)
}

private class Args(raw: Array<String>) {
    val command = raw.firstOrNull() ?: usage()
    private val values = HashMap<String, String>()
    private val flags = HashSet<String>()

    init {
        var i = 1
        while (i < raw.size) {
            val a = raw[i]
            if (!a.startsWith("--")) usage()
            if (i + 1 < raw.size && !raw[i + 1].startsWith("--")) { values[a.substring(2)] = raw[i + 1]; i += 2 } else { flags.add(a.substring(2)); i++ }
        }
    }

    fun str(name: String): String? = values[name]
    fun need(name: String): String = values[name] ?: run { System.err.println("нужен --$name"); exitProcess(2) }
    fun int(name: String): Int? = values[name]?.toInt()
    fun double(name: String): Double? = values[name]?.toDouble()
    fun flag(name: String): Boolean = name in flags
}

/** Текст из файла: при normalise — как на странице; затем кусок [from, to) по кодовым точкам. */
private fun readText(path: String, normaliseIt: Boolean, from: Int?, to: Int?): List<String> {
    var value = File(path).readText(Charsets.UTF_8)
    if (normaliseIt) value = normalise(value)
    val chars = codePoints(value)
    val a = (from ?: 0).coerceIn(0, chars.size)
    val b = (to ?: chars.size).coerceIn(a, chars.size)
    return chars.subList(a, b)
}

private fun digest(text: IntArray): Long {
    var h = 0x811C9DC5.toInt()
    for (x in text) h = (h xor x) * 16777619
    return unsigned(h)
}

private fun report(args: Args) {
    val t = Text(readText(args.need("file"), args.flag("normalise"), args.int("from"), args.int("to")))
    val spec = args.str("widths") ?: "auto"
    val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec) ?: run { System.err.println("неверные ширины"); exitProcess(2) }
    val ranges = rangesOf(widths)
    val memory = DetectorsMemory()
    val built = memory.build(t.text.copyOf(), t.symbols, ranges, args.int("k") ?: 2, args.double("tau"), args.int("near"), args.flag("keep-classes"),
        args.int("merge") ?: 80, budget = args.int("budget") ?: 0)
    val count = args.int("positions") ?: 40
    val positions = ArrayList<Map<String, Any?>>()
    if (t.n > 0) for (r in 0 until count) {
        val i = Math.floor((r + 0.5) * t.n / count).toInt()
        val windows = windowsAt(t, widths, ranges, i)
        val answer = queryAt(memory, t, widths, ranges, i, windows)
        positions.add(linkedMapOf(
            "i" to i,
            "windows" to windows.map { listOf(it.side, it.level, it.start, it.end, it.live, it.letters) },
            "answer" to answer.json(),
        ))
    }
    val out = linkedMapOf(
        "symbols" to t.symbols, "n" to t.n, "textDigest" to digest(t.text), "widths" to widths, "built" to built,
        "dump" to (if (args.flag("dump")) memory.dump(args.flag("keep-classes")) else null), "positions" to positions,
    )
    Json.write(out, File(args.need("out")))
}

private fun evaluate(args: Args) {
    val raw = File(args.need("book")).readText(Charsets.UTF_8)
    val e = SearchEval(raw, args.double("tau"), args.int("near"), args.flag("compact"), args.int("merge") ?: 80, args.flag("plain"), args.int("k") ?: 2,
        args.int("budget") ?: 0)
    args.int("seed")?.let { e.seed = it }
    val result = e.run(args.int("places") ?: 300, args.int("D") ?: 32, args.int("R") ?: 5000)
    val withMerge = LinkedHashMap(result).apply {
        put("merge", args.int("merge") ?: 80); put("merged", e.memory.chunks.perTier.map { it.merged })
        put("chunkNodes", e.built["nodes"]); put("MB", Math.round(e.memory.chunks.bytes() / 104857.6) / 10.0)
        put("compactMB", Math.round(e.memory.chunks.compact(false).bytes / 104857.6) / 10.0)
    }
    Json.write(withMerge, File(args.need("out")))
    System.err.println(String.format("первым %.2f %%, ±2 %.2f %%, обучение %.1f с, поиск %.2f мс на место, всего %.0f с",
        100 * (result["top1"] as Double), 100 * (result["near2"] as Double), e.buildSeconds, result["msPerQuery"] as Double, result["seconds"] as Double))
}

/** Обычное обучение по куску файла номеров (--ids, --to): время, узлы, память (без строк символов — для больших кусков). */
private fun profileIds(args: Args) {
    IdsFile(File(args.need("ids"))).use { whole ->
        val n = minOf(args.str("to")?.toLong() ?: whole.n, whole.n)
        require(n <= Int.MAX_VALUE) { "кусок больше Int" }
        val text = IntArray(n.toInt())
        var pos = 0
        while (pos < n) { val len = minOf(1 shl 20, (n - pos).toInt()); whole.read(pos.toLong(), text, pos, len); pos += len }
        val widths = automaticWidths(text.size)
        val memory = DetectorsMemory()
        val t0 = System.nanoTime()
        val built = memory.build(text, whole.symbols, rangesOf(widths), args.int("k") ?: 2, merge = args.int("merge") ?: 80, budget = args.int("budget") ?: 0)
        val sec = (System.nanoTime() - t0) / 1e9
        val sets = (built["sets"] as Map<*, *>?)?.get("nodes") as Int? ?: 0
        val compact = memory.chunks.compact(false)
        val out = linkedMapOf("chars" to n, "seconds" to sec, "nodes" to built["nodes"], "sets" to sets, "maxTier" to built["maxTier"],
            "merged" to memory.chunks.perTier.map { it.merged }, "candidates" to built["candidates"],
            "perTier" to memory.chunks.perTier.map { linkedMapOf("width" to it.width, "candidates" to it.candidates, "keptL" to it.keptL, "keptC" to it.keptC) },
            "MB" to Math.round((memory.chunks.bytes() + memory.sets.bytes()) / 104857.6) / 10.0,
            "compactMB" to Math.round((compact.bytes + memory.sets.bytes()) / 104857.6) / 10.0)
        System.err.println(Json.string(out))
        args.str("out")?.let { Json.write(out, File(it)) }
    }
}

private fun profile(args: Args) {
    if (args.str("ids") != null) { profileIds(args); return }
    val t = Text(readText(args.need("book"), true, args.int("from"), args.int("to")))
    val widths = automaticWidths(t.n)
    val ranges = rangesOf(widths)
    val runs = args.int("runs") ?: 3
    val rt = Runtime.getRuntime()
    for (run in 1..runs) {
        System.gc()
        val before = rt.totalMemory() - rt.freeMemory()
        val memory = DetectorsMemory()
        val t0 = System.nanoTime()
        memory.chunks.build(t.text.copyOf(), t.alphabet, ranges, args.int("k") ?: 2, merge = args.int("merge") ?: 80)
        val t1 = System.nanoTime()
        val wide = ArrayList<IntArray>()
        val L = widths.size
        for (side in 0..2) for (lv in 0 until L) if (widths[lv] >= DetectorsMemory.SETS_FROM) wide.add(ranges[side * L + lv])
        val sets = if (wide.isNotEmpty()) memory.sets.build(t.text.copyOf(), t.symbols, wide.toTypedArray(), args.int("k") ?: 2) else null
        val t2 = System.nanoTime()
        System.gc(); Thread.sleep(200); System.gc()
        val after = rt.totalMemory() - rt.freeMemory()
        val nodes = memory.chunks.stats()["nodes"] as Int
        println(String.format("прогон %d: символов %,d · обучение %.2f с (куски %.2f, наборы %.2f) · кусков %,d, наборов %,d · массивы %.0f МБ, куча после сборки мусора +%.0f МБ",
            run, t.n, (t2 - t0) / 1e9, (t1 - t0) / 1e9, (t2 - t1) / 1e9, nodes, (sets?.get("nodes") as Int?) ?: 0,
            (memory.chunks.bytes() + memory.sets.bytes()) / 1048576.0, (after - before) / 1048576.0))
    }
}

private fun encode(args: Args) {
    val input = args.need("in")
    val t0 = System.nanoTime()
    val stream = if (input == "-") System.`in` else File(input).inputStream()
    val (symbols, _, n) = stream.use { encodeText(it, args.flag("normalise"), File(args.need("out"))) }
    System.err.println(String.format("символов %,d, разных %,d · %.1f с", n, symbols.size, (System.nanoTime() - t0) / 1e9))
}

private fun train(args: Args) {
    IdsFile(File(args.need("ids"))).use { whole ->
        // --to — только первые столько символов файла
        val ids: SymbolSource = args.str("to")?.toLong()?.let { PrefixSource(whole, minOf(it, whole.n)) } ?: whole
        val counts = if (ids === whole) whole.counts else countSymbols(ids, whole.symbols.size)
        val spec = args.str("widths") ?: "auto"
        val widths = if (spec == "auto") automaticWidths(minOf(ids.n, Int.MAX_VALUE.toLong()).toInt()) else parseWidths(spec)!!
        val memory = DetectorsMemory()
        val t0 = System.nanoTime()
        val built = memory.buildStream(ids, whole.symbols, counts, rangesOf(widths), args.int("k") ?: 2, args.double("tau"), args.int("near"),
            args.int("threads") ?: maxOf(1, Runtime.getRuntime().availableProcessors() - 2), args.int("block") ?: (1 shl 16), { System.err.println(it) },
            args.int("merge") ?: 80, args.str("store")?.let { File(it) }, args.int("sieve") ?: 0, args.int("budget") ?: 0)
        val rt = Runtime.getRuntime()
        System.gc()
        System.err.println(String.format("обучение %.1f с · кусков %,d, наборов %,d · массивы %.0f МБ, куча %.0f МБ", (System.nanoTime() - t0) / 1e9,
            built["nodes"] as Int, ((built["sets"] as Map<*, *>?)?.get("nodes") as Int?) ?: 0,
            (memory.chunks.bytes() + memory.sets.bytes()) / 1048576.0, (rt.totalMemory() - rt.freeMemory()) / 1048576.0))
        args.str("out")?.let { Json.write(LinkedHashMap(built).apply { put("seconds", (System.nanoTime() - t0) / 1e9) }, File(it)) }
    }
}

private fun streamCheck(args: Args) {
    val path = args.need("file")
    val normaliseIt = args.flag("normalise")
    val from = args.int("from")
    val to = args.int("to")
    val chars = readText(path, normaliseIt, from, to)
    val t = Text(chars)
    val spec = args.str("widths") ?: "auto"
    val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec)!!
    val ranges = rangesOf(widths)
    val k = args.int("k") ?: 2
    val tau = args.double("tau")
    val near = args.int("near")
    val merge = args.int("merge") ?: 80
    val out = linkedMapOf<String, Any?>()
    val problems = ArrayList<String>()
    val work = File.createTempFile("stream-check", "").also { it.delete(); it.mkdirs() }
    try {
        // Файл номеров из исходного текста = normalise() всего текста (только без куска).
        if (normaliseIt && from == null && to == null) {
            val base = File(work, "raw")
            File(path).inputStream().use { encodeText(it, true, base) }
            IdsFile(base).use { ids ->
                val same = ids.symbols == t.symbols && ids.n == t.n.toLong() && run {
                    val got = IntArray(t.n); ids.read(0, got, 0, t.n); got.contentEquals(t.text)
                }
                out["encoder"] = same
                if (!same) problems.add("файл номеров ≠ normalise()")
            }
        }
        // Файл номеров из выбранного текста — для потокового обучения.
        val base = File(work, "piece")
        File(work, "piece.txt").writeText(chars.joinToString(""), Charsets.UTF_8)
        File(work, "piece.txt").inputStream().use { encodeText(it, false, base) }
        val direct = DetectorsMemory()
        val t0 = System.nanoTime()
        direct.build(t.text.copyOf(), t.symbols, ranges, k, tau, near, merge = merge, budget = args.int("budget") ?: 0)
        val t1 = System.nanoTime()
        val stream = DetectorsMemory()
        val messages = ArrayList<String>()
        IdsFile(base).use { ids ->
            check(ids.symbols == t.symbols)
            stream.buildStream(ids, ids.symbols, ids.counts, ranges, k, tau, near,
                args.int("threads") ?: maxOf(1, Runtime.getRuntime().availableProcessors() - 2), args.int("block") ?: (1 shl 16), { messages.add(it) }, merge,
                if (args.flag("store") || args.int("sieve") != null) File(work, "classes") else null, args.int("sieve") ?: 0, args.int("budget") ?: 0)
        }
        val t2 = System.nanoTime()
        out["seconds"] = linkedMapOf("build" to (t1 - t0) / 1e9, "stream" to (t2 - t1) / 1e9)
        out["passes"] = messages
        // Сито не знает, сколько было разных кусков (в таблицу попадают только прошедшие его): это число не сверяется.
        fun plain(b: Map<String, Any?>): String = if (args.int("sieve") == null) Json.string(b) else Json.string(LinkedHashMap(b).apply {
            remove("candidates"); remove("forgotten")
            put("perTier", (b["perTier"] as List<*>).map { LinkedHashMap(it as Map<*, *>).apply { remove("candidates") } })
        })
        val builtSame = plain(direct.built) == plain(stream.built)
        if (!builtSame) problems.add("числа обучения")
        val dumpA = direct.dump(false)
        val dumpB = stream.dump(false)
        for (key in dumpA.keys) if (Json.string(dumpA[key]) != Json.string(dumpB[key])) problems.add("память: $key")
        val count = args.int("positions") ?: 100
        var answers = 0
        var differ = 0
        if (t.n > 0) for (r in 0 until count) {
            val i = Math.floor((r + 0.5) * t.n / count).toInt()
            val windows = windowsAt(t, widths, ranges, i)
            val a = queryAt(direct, t, widths, ranges, i, windows).json()
            val b = queryAt(stream, t, widths, ranges, i, windows).json()
            answers++
            if (Json.string(a) != Json.string(b)) differ++
        }
        if (differ > 0) problems.add("ответы: $differ из $answers")
        out["nodes"] = direct.built["nodes"]
        out["sets"] = (direct.built["sets"] as Map<*, *>?)?.get("nodes")
        out["answers"] = answers
        out["problems"] = problems
        out["ok"] = problems.isEmpty()
    } finally {
        work.deleteRecursively()
    }
    Json.write(out, File(args.need("out")))
    System.err.println(if (problems.isEmpty()) "совпало" else "РАЗНИЦА: $problems")
}

private fun compactCheck(args: Args) {
    val t = Text(readText(args.need("file"), args.flag("normalise"), args.int("from"), args.int("to")))
    val spec = args.str("widths") ?: "auto"
    val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec)!!
    val ranges = rangesOf(widths)
    val memory = DetectorsMemory()
    memory.build(t.text.copyOf(), t.symbols, ranges, args.int("k") ?: 2, args.double("tau"), args.int("near"), merge = args.int("merge") ?: 80)
    val t0 = System.nanoTime()
    val compact = memory.compact()
    val compactSeconds = (System.nanoTime() - t0) / 1e9
    val problems = ArrayList<String>()
    // Каждый узел: слой, C ли, части (прежние номера), used.
    val d = memory.chunks.dump(false)
    val len = d["len"] as IntArray
    val used = d["used"] as IntArray
    val tier = d["tier"] as IntArray
    val pOff = d["pOff"] as IntArray
    val pCnt = d["pCnt"] as IntArray
    val pool = d["pool"] as IntArray
    val A = d["A"] as Int
    val N = d["N"] as Int
    if (compact.chunks.N != N) problems.add("узлов ${compact.chunks.N} ≠ $N")
    var nodesDiffer = 0
    val seen = BooleanArray(N)
    for (x in A until minOf(N, compact.chunks.N)) {
        val old = compact.chunks.oldOf[x]
        if (old < A || old >= N || seen[old]) { nodesDiffer++; continue }
        seen[old] = true
        val isC = len[old] % 2 == 1
        val want = "${tier[old]} $isC ${(0 until pCnt[old]).joinToString(",") { pool[pOff[old] + it].toString() }} ${used[old]}"
        if (compact.chunks.describeOld(x) != want) nodesDiffer++
    }
    if (nodesDiffer > 0) problems.add("узлы: $nodesDiffer")
    val count = args.int("positions") ?: 200
    var answers = 0
    var differ = 0
    var plainNanos = 0L
    var compactNanos = 0L
    for (r in 0 until count) {
        if (t.n == 0) break
        val i = Math.floor((r + 0.5) * t.n / count).toInt()
        val windows = windowsAt(t, widths, ranges, i)
        val q0 = System.nanoTime()
        val a = queryAt(memory, t, widths, ranges, i, windows)
        val q1 = System.nanoTime()
        val sides = (0..2).map { side -> windows.filter { it.live && it.side == side }.map { intArrayOf(it.start, it.end) } }
        val lo = maxOf(0, i - compact.reach - 1)
        val hi = minOf(t.n, i + compact.reach + 2)
        val setSides = (0..2).map { side -> windows.filter { it.live && it.side == side && widths[it.level] >= DetectorsMemory.SETS_FROM }.map { it.letters!! } }
        val b = compact.query(t.text.copyOfRange(lo, hi), lo, sides, t.text[i], setSides)
        val q2 = System.nanoTime()
        plainNanos += q1 - q0; compactNanos += q2 - q1
        answers++
        if (Json.string(a.json()) != Json.string(compact.toOld(b).json())) differ++
    }
    if (differ > 0) problems.add("ответы: $differ из $answers")
    val mb = { b: Long -> Math.round(b / 1048576.0 * 10) / 10.0 }
    val out = linkedMapOf(
        "ok" to problems.isEmpty(), "problems" to problems, "nodes" to N - A, "answers" to answers,
        "MB" to linkedMapOf("plain" to mb(memory.chunks.bytes()), "compact" to mb(compact.chunks.bytes), "compactUsed" to mb(compact.chunks.usedBytes),
            "sets" to mb(memory.sets.bytes())),
        "msPerAnswer" to linkedMapOf("plain" to plainNanos / 1e6 / maxOf(1, answers), "compact" to compactNanos / 1e6 / maxOf(1, answers)),
        "compactSeconds" to compactSeconds,
    )
    Json.write(out, File(args.need("out")))
    System.err.println(if (problems.isEmpty()) "совпало" else "РАЗНИЦА: $problems")
}

private fun growth(args: Args) {
    val chars = readText(args.need("book"), true, null, null)
    val merge = args.int("merge") ?: 80
    val rows = ArrayList<Map<String, Any?>>()
    for (frac in listOf(0.125, 0.25, 0.5, 1.0)) {
        val t = Text(chars.subList(0, (chars.size * frac).toInt()))
        val widths = automaticWidths(t.n)
        val ranges = rangesOf(widths)
        val memory = DetectorsMemory()
        val t0 = System.nanoTime()
        memory.build(t.text.copyOf(), t.symbols, ranges, 2, keepClasses = frac == 1.0 || frac == 0.125, merge = merge)
        val sec = (System.nanoTime() - t0) / 1e9
        val nodes = memory.built["nodes"] as Int
        // Согласие: класс окна L при поиске = класс при обучении (300 позиций, все слои).
        var windows = 0
        var differ = 0
        val classes = memory.chunks.keptRows
        if (classes != null) {
            val rnd = java.util.Random(7)
            repeat(300) {
                val i = rnd.nextInt(t.n)
                val sides = listOf(widths.indices.mapNotNull { lv -> val w = widths[lv]; if (i - w < 0) null else intArrayOf(i - w, i + 1) }, emptyList(), emptyList())
                val lo = maxOf(0, i - memory.reach - 1)
                val hi = minOf(t.n, i + memory.reach + 2)
                val a = memory.chunks.query(t.text.copyOfRange(lo, hi), lo, sides)
                for ((j, w) in sides[0].withIndex()) {
                    val len = w[1] - w[0]
                    val lv = widths.indexOfFirst { it + 1 == len }
                    if (lv < 0 || lv + 1 >= classes.size) continue
                    windows++
                    if (a.results[0][j].id != classes[lv + 1][i]) differ++
                }
            }
        }
        val row = linkedMapOf<String, Any?>("chars" to t.n, "nodes" to nodes, "perChar" to nodes.toDouble() / t.n, "merged" to memory.chunks.perTier.map { it.merged },
            "MB" to Math.round(memory.chunks.bytes() / 104857.6) / 10.0, "seconds" to sec, "classWindows" to windows, "classDiffer" to differ)
        rows.add(row)
        System.err.println(Json.string(row))
    }
    args.str("out")?.let { Json.write(rows, File(it)) }
}

/** Согласие поиска с обучением: класс окна L при поиске = класс этого окна при обучении (positions мест, все слои). */
private fun classesAgree(memory: DetectorsMemory, t: Text, widths: IntArray, positions: Int): Pair<Int, Int> {
    val classes = memory.chunks.keptRows ?: return Pair(0, 0)
    var windows = 0
    var differ = 0
    val rnd = java.util.Random(7)
    repeat(positions) {
        val i = rnd.nextInt(t.n)
        val sides = listOf(widths.indices.mapNotNull { lv -> val w = widths[lv]; if (i - w < 0) null else intArrayOf(i - w, i + 1) }, emptyList(), emptyList())
        val lo = maxOf(0, i - memory.reach - 1)
        val hi = minOf(t.n, i + memory.reach + 2)
        val a = memory.chunks.query(t.text.copyOfRange(lo, hi), lo, sides)
        for ((j, w) in sides[0].withIndex()) {
            val lv = widths.indexOfFirst { it + 1 == w[1] - w[0] }
            if (lv < 0 || lv + 1 >= classes.size) continue
            windows++
            if (a.results[0][j].id != classes[lv + 1][i]) differ++
        }
    }
    return Pair(windows, differ)
}

private fun classesCheck(args: Args) {
    val t = Text(readText(args.need("file"), args.flag("normalise"), args.int("from"), args.int("to")))
    val spec = args.str("widths") ?: "auto"
    val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec)!!
    val memory = DetectorsMemory()
    memory.build(t.text.copyOf(), t.symbols, rangesOf(widths), args.int("k") ?: 2, args.double("tau"), args.int("near"), true, args.int("merge") ?: 80)
    val (windows, differ) = classesAgree(memory, t, widths, args.int("positions") ?: 300)
    val out = linkedMapOf("ok" to (windows > 0 && differ == 0), "windows" to windows, "differ" to differ, "nodes" to memory.built["nodes"],
        "merged" to memory.chunks.perTier.map { it.merged })
    Json.write(out, File(args.need("out")))
    System.err.println(if (differ == 0) "согласие: $windows окон" else "РАЗНИЦА: $differ из $windows")
}

/** Быстрое обучение = прямое (один поток, близкие — по строковым ключам, наборы — после кусков): числа, массивы, ответы. */
private fun speedCheck(args: Args) {
    val t = Text(readText(args.need("file"), args.flag("normalise"), args.int("from"), args.int("to")))
    val spec = args.str("widths") ?: "auto"
    val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec)!!
    val ranges = rangesOf(widths)
    val k = args.int("k") ?: 2
    val merge = args.int("merge") ?: 80
    val direct = DetectorsMemory()
    val t0 = System.nanoTime()
    direct.build(t.text.copyOf(), t.symbols, ranges, k, args.double("tau"), args.int("near"), true, merge, threads = 1, direct = true,
        budget = args.int("budget") ?: 0)
    val t1 = System.nanoTime()
    val fast = DetectorsMemory()
    fast.build(t.text.copyOf(), t.symbols, ranges, k, args.double("tau"), args.int("near"), true, merge, budget = args.int("budget") ?: 0)
    val t2 = System.nanoTime()
    val problems = ArrayList<String>()
    if (Json.string(direct.built) != Json.string(fast.built)) problems.add("числа обучения")
    val da = direct.dump(true)
    val db = fast.dump(true)
    for (key in da.keys) if (Json.string(da[key]) != Json.string(db[key])) problems.add("память: $key")
    val count = args.int("positions") ?: 100
    var answers = 0
    var differ = 0
    for (r in 0 until count) {
        if (t.n == 0) break
        val i = Math.floor((r + 0.5) * t.n / count).toInt()
        val windows = windowsAt(t, widths, ranges, i)
        answers++
        if (Json.string(queryAt(direct, t, widths, ranges, i, windows).json()) != Json.string(queryAt(fast, t, widths, ranges, i, windows).json())) differ++
    }
    if (differ > 0) problems.add("ответы: $differ из $answers")
    val out = linkedMapOf("ok" to problems.isEmpty(), "problems" to problems, "nodes" to direct.built["nodes"], "answers" to answers,
        "seconds" to linkedMapOf("direct" to (t1 - t0) / 1e9, "fast" to (t2 - t1) / 1e9))
    Json.write(out, File(args.need("out")))
    System.err.println((if (problems.isEmpty()) "совпало" else "РАЗНИЦА: $problems") + String.format(" · прямое %.1f с, быстрое %.1f с", (t1 - t0) / 1e9, (t2 - t1) / 1e9))
}

/**
 * Ленивые классы окон поиска (query(lazy = true)) = расчёт всех окон контекста по слоям: ответ каждого места — узлы,
 * близость, точное ли, проверки каждого окна, узлы рисунка, ответ наборов — тот же; меньше только общее число проверок.
 */
private fun lazyCheck(args: Args) {
    val t = Text(readText(args.need("file"), args.flag("normalise"), args.int("from"), args.int("to")))
    val spec = args.str("widths") ?: "auto"
    val widths = if (spec == "auto") automaticWidths(t.n) else parseWidths(spec)!!
    val ranges = rangesOf(widths)
    val memory = DetectorsMemory()
    val trained = args.flag("trained")  // ленивый поиск с готовыми классами окон обучения
    memory.build(t.text.copyOf(), t.symbols, ranges, args.int("k") ?: 2, args.double("tau"), args.int("near"), trained, args.int("merge") ?: 80)
    val count = args.int("positions") ?: 100
    val onlyLazy = args.flag("only-lazy")  // без расчёта всех окон (для разбора времени)
    var answers = 0
    var differ = 0
    var eagerNs = 0L
    var lazyNs = 0L
    var eagerChecks = 0L
    var lazyChecks = 0L
    fun same(a: DetectorsAnswer): String = Json.string(LinkedHashMap(a.json()).apply { remove("checks") })
    for (r in 0 until count) {
        if (t.n == 0) break
        val i = Math.floor((r + 0.5) * t.n / count).toInt()
        val windows = windowsAt(t, widths, ranges, i)
        val t0 = System.nanoTime()
        val a = if (onlyLazy) null else queryAt(memory, t, widths, ranges, i, windows)
        val t1 = System.nanoTime()
        val b = queryAt(memory, t, widths, ranges, i, windows, lazy = true, trained = trained)
        val t2 = System.nanoTime()
        eagerNs += t1 - t0; lazyNs += t2 - t1
        eagerChecks += a?.chunks?.checks ?: 0; lazyChecks += b.chunks.checks
        answers++
        if (a != null && same(a) != same(b)) differ++
    }
    if (LazyStats.enabled) {
        // Разбор по слоям: окна, посчитанные лениво (классы окон ниже), и окна самого места (ближайший у окон не длины слоя).
        System.err.println("разбор ленивого поиска на $answers мест (на место):")
        for (tt in 0 until widths.size) {
            val c = LazyStats.computed[tt]; val an = LazyStats.ansNear[tt]
            if (c == 0L && an == 0L) continue
            System.err.println(String.format("слой %2d (ширина %6d): готовых %,9.0f, окон %,10.0f (точно %,9.0f, ближайший %,9.0f), шагов %,12.0f, %8.1f мс · окна места: ближайший %4.1f, шагов %,10.0f, %7.1f мс",
                tt, widths[tt], LazyStats.known[tt].toDouble() / answers, c.toDouble() / answers, LazyStats.exact[tt].toDouble() / answers, LazyStats.near[tt].toDouble() / answers,
                LazyStats.steps[tt].toDouble() / answers, LazyStats.ns[tt] / 1e6 / answers,
                an.toDouble() / answers, LazyStats.ansSteps[tt].toDouble() / answers, LazyStats.ansNs[tt] / 1e6 / answers))
        }
    }
    val out = linkedMapOf("ok" to (differ == 0), "answers" to answers, "differ" to differ,
        "msPerQuery" to linkedMapOf("all" to eagerNs / 1e6 / max(1, answers), "lazy" to lazyNs / 1e6 / max(1, answers)),
        "checks" to linkedMapOf("all" to eagerChecks, "lazy" to lazyChecks))
    Json.write(out, File(args.need("out")))
    System.err.println((if (differ == 0) "совпало" else "РАЗНИЦА: $differ из $answers") +
        String.format(" · на место: все окна %.1f мс, лениво %.2f мс", eagerNs / 1e6 / max(1, answers), lazyNs / 1e6 / max(1, answers)))
}

fun main(raw: Array<String>) {
    val args = Args(raw)
    when (args.command) {
        "report" -> report(args)
        "eval" -> evaluate(args)
        "profile" -> profile(args)
        "encode" -> encode(args)
        "train" -> train(args)
        "stream-check" -> streamCheck(args)
        "compact-check" -> compactCheck(args)
        "growth" -> growth(args)
        "classes-check" -> classesCheck(args)
        "speed-check" -> speedCheck(args)
        "lazy-check" -> lazyCheck(args)
        "serve" -> {
            // По умолчанию — страница и книга рядом с jar: text_detectors/kotlin/build/libs/… → text_detectors/…, data/…
            val home = File(Args::class.java.protectionDomain.codeSource.location.toURI()).parentFile.parentFile.parentFile.parentFile
            serve(args.int("port") ?: 8780, File(args.str("page") ?: File(home, "detectors-encoding-27.html").path),
                File(args.str("book") ?: File(home.parentFile, "data/text/browser/warandpeace.txt").path))
            Thread.currentThread().join()
        }
        else -> usage()
    }
}
