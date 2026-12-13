package damp.text.detectors

// Версия 26: две памяти в одном — куски (все окна; точное место) и наборы (окна шире SETS_FROM; район). Перенос
// обработчика сообщений фонового потока страницы text_detectors/detectors-encoding-26.html.

class DetectorsAnswer(val chunks: ChunksAnswer, val sets: SetsAnswer?) {
    val checks: Int get() = chunks.checks + (sets?.checks ?: 0)

    fun json(): Map<String, Any?> = linkedMapOf(
        "results" to chunks.results.map { side -> side.map { it.json() } },
        "nodes" to chunks.nodes,
        "checks" to checks,
        "sets" to sets?.let {
            linkedMapOf("results" to it.results.map { side -> side.map { r -> r.json() } }, "nodes" to it.nodes, "checks" to it.checks)
        },
    )
}

class DetectorsMemory {
    val chunks = ChunksMemory()
    val sets = SetsMemory()
    var haveSets = false; private set
    var built: Map<String, Any?> = emptyMap(); private set

    val reach: Int get() = chunks.reach

    /**
     * Обучение на тексте (номера символов), symbols — символы (для хешей наборов), ranges — окна всех слоёв
     * (по сторонам L, C, R); tau, near — порог класса и кандидатов кусков (по умолчанию 0.75 и 32).
     */
    fun build(text: IntArray, symbols: List<String>, ranges: Array<IntArray>, k: Int, tau: Double? = null, near: Int? = null,
              keepClasses: Boolean = false, merge: Int = 80, threads: Int = maxOf(1, Runtime.getRuntime().availableProcessors() - 2),
              direct: Boolean = false, budget: Int = 0): Map<String, Any?> {
        val L = ranges.size / 3
        val wide = ArrayList<IntArray>()
        for (side in 0..2) for (lv in 0 until L) if (-ranges[lv][0] >= SETS_FROM) wide.add(ranges[side * L + lv])
        haveSets = wide.isNotEmpty()
        // Наборы — одновременно с кусками в своём потоке (direct — по очереди, прямой путь для сверки).
        val setsTask = if (haveSets && !direct) java.util.concurrent.CompletableFuture.supplyAsync({ sets.build(text, symbols, wide.toTypedArray(), k) },
            java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "наборы").apply { isDaemon = true } }) else null
        chunks.build(text, symbols.size, ranges, k, tau, near, keepClasses, merge, threads, direct, budget)
        val a = chunks.stats()
        val b = if (setsTask != null) setsTask.get() else if (haveSets) sets.build(text, symbols, wide.toTypedArray(), k) else null
        built = LinkedHashMap(a).apply { put("sets", b); put("setsFrom", SETS_FROM); put("setsWeight", SETS_WEIGHT); put("learned", false) }
        return built
    }

    /**
     * Потоковое обучение (тот же результат, что [build]): текст — из source, читается кусками. Куски — проходами по слоям
     * в threads потоков (блоки по block символов), наборы — одним проходом в своём потоке, одновременно с кусками.
     * letterCounts — сколько раз встречен каждый символ (из файла номеров).
     */
    fun buildStream(source: SymbolSource, symbols: List<String>, letterCounts: LongArray, ranges: Array<IntArray>, k: Int, tau: Double? = null,
                    near: Int? = null, threads: Int = maxOf(1, Runtime.getRuntime().availableProcessors() - 2), block: Int = 1 shl 16,
                    progress: ((String) -> Unit)? = null, merge: Int = 80, store: java.io.File? = null, sieveBits: Int = 0, budget: Int = 0): Map<String, Any?> {
        val L = ranges.size / 3
        val wide = ArrayList<IntArray>()
        for (side in 0..2) for (lv in 0 until L) if (-ranges[lv][0] >= SETS_FROM) wide.add(ranges[side * L + lv])
        // DETECTORS_NO_SETS=1 — без наборов (только для разбора памяти потокового обучения)
        haveSets = wide.isNotEmpty() && System.getenv("DETECTORS_NO_SETS") != "1"
        val setsTask = if (haveSets) java.util.concurrent.CompletableFuture.supplyAsync({
            val t0 = System.nanoTime()
            val r = sets.buildStream(source, symbols, wide.toTypedArray(), k)
            progress?.invoke(String.format("наборы: узлов %,d · %.1f с · массивы %.0f МБ", r["nodes"] as Int, (System.nanoTime() - t0) / 1e9, sets.bytes() / 1048576.0))
            r
        }, java.util.concurrent.Executors.newSingleThreadExecutor { r -> Thread(r, "наборы").apply { isDaemon = true } }) else null
        chunks.buildStream(source, letterCounts, ranges, k, tau, near, threads, block, progress, merge, store, sieveBits, budget)
        val a = chunks.stats()
        val b = setsTask?.get()
        built = LinkedHashMap(a).apply { put("sets", b); put("setsFrom", SETS_FROM); put("setsWeight", SETS_WEIGHT); put("learned", false) }
        return built
    }

    /** Поиск: ctx/offset/sides — для кусков (места окон), c0 — символ позиции, setSides — наборы букв широких окон. */
    fun query(ctx: IntArray, offset: Int, sides: List<List<IntArray>>, c0: Int, setSides: List<List<IntArray>>?, lazy: Boolean = false,
              known: ((Int, Int) -> Int)? = null): DetectorsAnswer {
        val a = chunks.query(ctx, offset, sides, lazy, known)
        val b = if (haveSets && setSides != null) sets.query(c0, setSides) else null
        return DetectorsAnswer(a, b)
    }

    fun dump(withClasses: Boolean = true): Map<String, Any?> =
        LinkedHashMap(chunks.dump(withClasses)).apply { put("sets", if (haveSets) sets.dump() else null) }

    companion object {
        const val SETS_FROM = 1025
        const val SETS_WEIGHT = 0.5
    }
}

/** Запрос к памяти для позиции i текста (как requestGraph страницы): окна позиции, кусок текста вокруг, наборы. */
fun queryAt(memory: DetectorsMemory, t: Text, widths: IntArray, ranges: Array<IntArray>, i: Int, windows: List<Window> = windowsAt(t, widths, ranges, i),
            lazy: Boolean = false, trained: Boolean = false): DetectorsAnswer {
    val sides = (0..2).map { side -> windows.filter { it.live && it.side == side }.map { intArrayOf(it.start, it.end) } }
    val lo = maxOf(0, i - memory.reach - 1)
    val hi = minOf(t.n, i + memory.reach + 2)
    val setSides = (0..2).map { side -> windows.filter { it.live && it.side == side && widths[it.level] >= DetectorsMemory.SETS_FROM }.map { it.letters!! } }
    // trained — текст тот, на котором училась память (с классами окон обучения): готовые классы окон берутся оттуда.
    val kept = if (trained) memory.chunks.keptRows else null
    val known: ((Int, Int) -> Int)? = kept?.let { rows -> { tier: Int, q: Int -> if (tier + 1 < rows.size) rows[tier + 1][lo + q] else UNKNOWN } }
    return memory.query(t.text.copyOfRange(lo, hi), lo, sides, t.text[i], setSides, lazy, known)
}

/** Версия 26 со сжатой без потерь памятью кусков ([CompactChunks]); наборы — те же. Ответы те же, номера кусков — новые. */
class CompactDetectorsMemory(val chunks: CompactChunks, val sets: SetsMemory?) {
    val reach: Int get() = chunks.reach

    fun query(ctx: IntArray, offset: Int, sides: List<List<IntArray>>, c0: Int, setSides: List<List<IntArray>>?): DetectorsAnswer =
        DetectorsAnswer(chunks.query(ctx, offset, sides), if (sets != null && setSides != null) sets.query(c0, setSides) else null)

    /** Ответ с прежними номерами кусков (для сверки с несжатой памятью). */
    fun toOld(a: DetectorsAnswer): DetectorsAnswer {
        val old = { x: Int -> if (x < 0) x else chunks.oldOf[x] }
        val results = a.chunks.results.map { side -> side.map { WindowAnswer(old(it.id), it.cos, it.exact, it.checks) } }
        val nodes = a.chunks.nodes.map { n ->
            LinkedHashMap(n).apply { put("id", old(n["id"] as Int)); put("parts", (n["parts"] as IntArray).map(old).toIntArray()) }
        }
        return DetectorsAnswer(ChunksAnswer(results, nodes, a.chunks.checks), a.sets)
    }
}

fun DetectorsMemory.compact(keepUsed: Boolean = true): CompactDetectorsMemory = CompactDetectorsMemory(chunks.compact(keepUsed), if (haveSets) sets else null)
