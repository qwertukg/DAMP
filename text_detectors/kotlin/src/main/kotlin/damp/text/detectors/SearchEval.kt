package damp.text.detectors

import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

// Нечёткий поиск места — перенос text_detectors/tools/search_eval.js (вид «combo» — страница 26). Код места с опечаткой
// сравнивается (косинус) с кодом того же места книги, 2·D соседних мест и R случайных (один набор на все запросы; места
// ближе D к верному не берутся). Код места — найденные узлы (точно или по близости не ниже 0.8), вес — сколько окон нашли
// узел (узлы наборов — с весом наборов). top1 — верное место похоже больше всех (при равенстве — доля), near2 — самое
// похожее не дальше 2 от верного. Случайные числа, порядок мест и опечаток — те же, что у search_eval.js.

class SearchEval(raw: String, private val tau: Double? = null, private val near: Int? = null, compact: Boolean = false, merge: Int = 80,
                 private val plain: Boolean = false, private val k: Int = 2, budget: Int = 0) {
    private val TAU = 0.8
    private val text: IntArray
    private val symbols: List<String>
    private val n: Int
    private val A: Int
    private val occStart: IntArray
    private val occ: IntArray
    private val widths: IntArray
    private val ranges: Array<IntArray>
    val memory = DetectorsMemory()
    val buildSeconds: Double
    val built: Map<String, Any?>
    /** Сжатая без потерь память (если compact): поиск идёт по ней. */
    val compactMemory: CompactDetectorsMemory?
    var queries = 0; private set
    var queryNanos = 0L; private set

    init {
        val t = Text(normalise(raw))
        text = t.text; symbols = t.symbols; n = t.n; A = t.alphabet; occStart = t.occStart; occ = t.occ
        widths = automaticWidths(n)
        ranges = rangesOf(widths)
        val t0 = System.nanoTime()
        // Классы окон обучения хранятся: при поиске окна, не задетые правкой, берут класс оттуда (он тот же).
        built = memory.build(text.copyOf(), symbols, ranges, k, tau, near, keepClasses = !plain && !compact, merge = merge, budget = budget)
        buildSeconds = (System.nanoTime() - t0) / 1e9
        compactMemory = if (compact) memory.compact() else null
    }

    private fun hasIn(c: Int, s: Int, e: Int): Boolean {
        if (s >= e) return false
        var lo = occStart[c]
        var hi = occStart[c + 1]
        while (lo < hi) { val m = (lo + hi) ushr 1; if (occ[m] < s) lo = m + 1 else hi = m }
        return lo < occStart[c + 1] && occ[lo] < e
    }

    /** Текст с правкой: символы [p, q) заменены на patch. */
    inner class Patched(val p: Int, val q: Int, val patch: IntArray) {
        val len = patch.size
        val shift = q - p - len
        val size = n - (q - p) + len
        fun at(k: Int): Int = if (k < p) text[k] else if (k < p + len) patch[k - p] else text[k + shift]
        fun letters(s: Int, e: Int): IntArray {
            val out = LinkedHashSet<Int>()
            if (e - s <= 600) {
                for (k in s until e) out.add(at(k))
            } else {
                for (k in max(s, p) until min(e, p + len)) out.add(at(k))
                val parts = ArrayList<IntArray>()
                if (s < min(e, p)) parts.add(intArrayOf(s, min(e, p)))
                if (max(s, p + len) < e) parts.add(intArrayOf(max(s, p + len) + shift, e + shift))
                for (xy in parts) for (c in 0 until A) if (!out.contains(c) && hasIn(c, xy[0], xy[1])) out.add(c)
            }
            val r = out.toIntArray()
            r.sort()
            return r
        }
    }

    private val book = Patched(0, 0, IntArray(0))

    private fun spansAt(t: Patched, i: Int): List<List<IntArray>> = (0..2).map { side ->
        val out = ArrayList<IntArray>()
        var ps = -1
        var pe = -1
        for (lv in widths.indices) {
            val r = ranges[side * widths.size + lv]
            val s = max(0, i + r[0])
            val e = min(t.size, i + r[1] + 1)
            if (s == ps && e == pe) continue
            ps = s; pe = e
            out.add(intArrayOf(s, e))
        }
        out
    }

    /** Код места i текста t: узел → вес (порядок — первое появление, как у Map в JavaScript). */
    fun code(t: Patched, i: Int): LinkedHashMap<Long, Double> {
        val m = LinkedHashMap<Long, Double>()
        val reach = built["reach"] as Int
        val setsFrom = built["setsFrom"] as Int
        val setsWeight = built["setsWeight"] as Double
        val lo = max(0, i - reach - 1)
        val hi = min(t.size, i + reach + 2)
        val ctx = IntArray(hi - lo) { t.at(lo + it) }
        val spans = spansAt(t, i)
        // Наборы букв широких окон (search_eval.js считает наборы всех окон и берёт широкие — результат тот же).
        val setSides = (0..2).map { side ->
            val keep = ArrayList<IntArray>()
            var ps = -1
            var pe = -1
            for (lv in widths.indices) {
                val r = ranges[side * widths.size + lv]
                val s = max(0, i + r[0])
                val e = min(t.size, i + r[1] + 1)
                if (s == ps && e == pe) continue
                ps = s; pe = e
                if (widths[lv] >= setsFrom) keep.add(t.letters(s, e))
            }
            keep
        }
        val q0 = System.nanoTime()
        // Классы окон — лениво (только те, от которых зависит ответ); окна, не задетые правкой, — готовые классы обучения
        // (класс окна зависит только от его текста): узлы и близость те же, мера та же до знака. plain — все окна заново.
        val kept = memory.chunks.keptRows
        val known: ((Int, Int) -> Int)? = if (kept == null) null else { tier: Int, x: Int ->
            if (tier + 1 >= kept.size) UNKNOWN else {
                val b = lo + x
                val a = b - widths[tier]
                if (b < t.p) kept[tier + 1][b] else if (a >= t.p + t.len) kept[tier + 1][b + t.shift] else UNKNOWN
            }
        }
        val answer = compactMemory?.query(ctx, lo, spans, t.at(i), setSides)
            ?: memory.query(ctx, lo, spans, t.at(i), setSides, lazy = !plain, known = known)
        queryNanos += System.nanoTime() - q0; queries++
        for (list in answer.chunks.results) for (r in list) if (r.id >= 0 && (r.exact || r.cos >= TAU)) {
            val key = r.id.toLong()
            m[key] = (m[key] ?: 0.0) + 1.0
        }
        answer.sets?.let { s ->
            for (list in s.results) for (r in list) if (r.id >= 0 && (r.exact || r.cos >= TAU)) {
                val key = (1L shl 40) + r.id
                m[key] = (m[key] ?: 0.0) + setsWeight
            }
        }
        return m
    }

    private fun cosine(x: Map<Long, Double>, y: Map<Long, Double>): Double {
        var d = 0.0
        var a = 0.0
        var b = 0.0
        for ((k, v) in x) { a += v * v; val u = y[k]; if (u != null && u != 0.0) d += v * u }
        for (v in y.values) b += v * v
        return if (a != 0.0 && b != 0.0) d / sqrt(a * b) else 0.0
    }

    /** Зерно случайных чисел (2026 — как у search_eval.js). */
    var seed = 2026
    private fun rand(): Double { seed = seed * 1103515245 + 12345; return unsigned(seed) / TWO32 }

    /** Замер на places местах; D соседей с каждой стороны, R случайных мест. */
    fun run(places: Int, D: Int = 32, R: Int = 5000, name: String = "v26 (Kotlin)"): Map<String, Any?> {
        val letterIds = symbols.indices.filter { Character.isLetter(symbols[it].codePointAt(0)) }.toIntArray()
        val isLetter = BooleanArray(A).also { for (c in letterIds) it[c] = true }
        fun other(c: Int): Int {
            var x: Int
            do x = letterIds[floor(rand() * letterIds.size).toInt()] while (x == c)
            return x
        }
        val changes: List<Pair<String, (Int) -> Patched>> = listOf(
            "замена буквы на позиции" to { i -> Patched(i, i + 1, intArrayOf(other(text[i]))) },
            "замена буквы через 3" to { i -> Patched(i + 3, i + 4, intArrayOf(other(text[i + 3]))) },
            "перестановка двух соседних справа" to { i -> Patched(i + 1, i + 3, intArrayOf(text[i + 2], text[i + 1])) },
            "вставка буквы справа" to { i -> Patched(i + 1, i + 1, intArrayOf(other(-1))) },
            "пропуск буквы справа" to { i -> Patched(i + 1, i + 2, IntArray(0)) },
        )
        val placeList = IntList()
        while (placeList.size < places) {
            val i = 1000 + floor(rand() * (n - 2000)).toInt()
            if (isLetter[text[i]]) placeList.add(i)
        }
        val stats = changes.map { DoubleArray(5) }  // top1, near2, simTrue, simNeighbour, simRandom
        val t0 = System.nanoTime()
        class Cand(val d: Int, val at: Int, val c: Map<Long, Double>)
        val pool = ArrayList<Cand>()
        for (r in 0 until R) { val at = 1000 + floor(rand() * (n - 2000)).toInt(); pool.add(Cand(Int.MAX_VALUE, at, code(book, at))) }
        for (pi in 0 until placeList.size) {
            val i = placeList[pi]
            val truth = code(book, i)
            val cand = ArrayList(pool)
            for (d in -D..D) if (d != 0) cand.add(Cand(d, 0, code(book, i + d)))
            for ((ci, change) in changes.withIndex()) {
                val q = code(change.second(i), i)
                val sTrue = cosine(q, truth)
                val st = stats[ci]
                var best = -1.0
                var bestD = 0
                var ties = 0
                var bestNeighbour = 0.0
                var bestRandom = 0.0
                for (x in cand) {
                    if (x.d == Int.MAX_VALUE && abs(x.at - i) <= D) continue
                    val s = cosine(q, x.c)
                    if (x.d == Int.MAX_VALUE) bestRandom = max(bestRandom, s) else bestNeighbour = max(bestNeighbour, s)
                    if (s > best + 1e-12) { best = s; bestD = x.d; ties = 0 } else if (abs(s - best) <= 1e-12) ties++
                }
                if (sTrue > best + 1e-12) st[0] += 1.0
                else if (abs(sTrue - best) <= 1e-12) st[0] += 1.0 / (ties + 2)
                if (sTrue >= best - 1e-12 || (bestD != Int.MAX_VALUE && abs(bestD) <= 2)) st[1] += 1.0
                st[2] += sTrue; st[3] += bestNeighbour; st[4] += bestRandom
            }
        }
        val fields = listOf("top1", "near2", "simTrue", "simNeighbour", "simRandom")
        val per = LinkedHashMap<String, Map<String, Double>>()
        for ((ci, change) in changes.withIndex()) per[change.first] = linkedMapOf(*fields.mapIndexed { f, name -> name to stats[ci][f] / places }.toTypedArray())
        fun mean(f: String): Double = per.values.fold(0.0) { a, v -> a + v.getValue(f) } / changes.size
        return linkedMapOf(
            "name" to name, "places" to places, "D" to D, "R" to R,
            "top1" to mean("top1"), "near2" to mean("near2"), "simTrue" to mean("simTrue"), "simNeighbour" to mean("simNeighbour"),
            "simRandom" to mean("simRandom"), "per" to per,
            "parts" to listOf(linkedMapOf(
                "file" to "kotlin", "kind" to "combo", "k" to k, "minW" to 1, "maxW" to null, "weight" to 1, "layers" to widths.size,
                "nodes" to (built["nodes"] as Int) + (((built["sets"] as Map<*, *>?)?.get("nodes") as Int?) ?: 0),
                "mb" to null, "seconds" to buildSeconds,
            )),
            "msPerQuery" to queryNanos / 1e6 / queries, "seconds" to (System.nanoTime() - t0) / 1e9,
        )
    }
}
