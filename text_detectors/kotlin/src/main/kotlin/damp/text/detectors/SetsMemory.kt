@file:Suppress("PropertyName", "LocalVariableName", "PrivatePropertyName")

package damp.text.detectors

import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.sqrt

// Память наборов широких окон (как версия 20) — перенос setsMemory страницы text_detectors/detectors-encoding-26.html;
// имена — как там. Устройство — docs/DETECTORS_ENCODING.md, «Память — вложенный граф детекторов», «Алгоритмы фонового
// потока», «Поиск без таблицы».
//
// Узел — набор букв окна (маска W слов), вложенность — самый крупный оставшийся нижний той же цепочки окон позиции.
// Обучение одним проходом при k ≤ 2 (переходы между всеми, чистка — мост через забытые), двумя проходами при k от 3.

class SetsAnswer(val results: List<List<WindowAnswer>>, val nodes: List<Map<String, Any?>>, val checks: Int)

class SetsMemory {
    private val TAU = 0.8
    private val FALLBACK = 1000
    private val ALL_SIDES = 7
    private val ID_BITS = 29
    private val ID_MASK = (1 shl ID_BITS) - 1
    private val LOAD = 0.8
    private val PAIR_LOAD = 0.75
    private var source: SymbolSource = ArraySource(IntArray(0))
    private var n = 0L
    private var A = 0
    private var W = 1
    private var L = 0
    private var rangeL = IntArray(0)
    private var rangeR = IntArray(0)
    private var keyA = IntArray(0)
    private var keyB = IntArray(0)
    private var k = 2
    private var learned = false
    // Узлы: маска букв, число букв, число позиций, самый узкий слой, стороны, метка позиции (при обучении), начала цепочек.
    private var cap = 0
    var N = 0; private set
    private var masks = IntArray(0)
    private var size = IntArray(0)
    private var used = IntArray(0)
    private var level = ByteArray(0)
    private var sides = ByteArray(0)
    private var seenAt = LongArray(0)
    private var start1 = ByteArray(0)
    // Таблица «набор → узел» (при обучении): номер узла и отпечаток.
    private var tcap = 0
    private var tid = IntArray(0)
    private var tfp = ShortArray(0)
    private var tscale = 0.0
    // Множество переходов (при обучении): верхний со сторонами в старших битах, нижний.
    private var pcap = 0
    private var pu = IntArray(0)
    private var pd = IntArray(0)
    private var pcount = 0
    private var pscale = 0.0
    // Переходы «нижний → верхние» (CSR).
    private var upOff = IntArray(0)
    private var upAdj = IntArray(0)
    // После чистки: самый крупный оставшийся нижний, входы цепочек по буквам.
    private var lowerOf = IntArray(0)
    private var entryOff = IntArray(0)
    private var entryAdj = IntArray(0)

    private inline fun lettersOf(id: Int, f: (Int) -> Unit) {
        for (w in 0 until W) {
            var m = masks[id * W + w]
            while (m != 0) {
                val t = m and -m
                m = m xor t
                f(w * 32 + 31 - Integer.numberOfLeadingZeros(t))
            }
        }
    }

    private fun allocate(c: Int) {
        fun grow(old: IntArray, per: Int, fill: Int? = null): IntArray {
            val x = IntArray(c * per)
            if (fill != null) x.fill(fill)
            old.copyInto(x, 0, 0, minOf(old.size, c * per))
            return x
        }
        fun growB(old: ByteArray): ByteArray = old.copyOf(c)
        masks = grow(masks, W); size = grow(size, 1); used = grow(used, 1); level = growB(level)
        sides = growB(sides); start1 = growB(start1); cap = c
        val s2 = LongArray(c) { -1L }
        seenAt.copyInto(s2, 0, 0, minOf(seenAt.size, c)); seenAt = s2
    }

    private fun trim() {
        masks = masks.copyOf(N * W); size = size.copyOf(N); used = used.copyOf(N); level = level.copyOf(N)
        sides = sides.copyOf(N); start1 = start1.copyOf(N); seenAt = LongArray(0); cap = N
    }

    // ---------------------------------------------------------------- таблица «набор → узел»
    private fun tableInit(c: Int) { tcap = c; tscale = c / TWO32; tid = IntArray(c) { -1 }; tfp = ShortArray(c) }
    private fun fingerprint(a: Int, b: Int): Short = ((a xor (b shl 11)) and 0xFFFF).toShort()

    /** Ячейка набора (маска m с отступом o, хеш a, b): занятая этим набором или первая пустая. */
    private fun slotOf(a: Int, b: Int, m: IntArray, o: Int): Int {
        val fp = fingerprint(a, b)
        var h = slot(mix(a, b), tscale)
        while (true) {
            val id = tid[h]
            if (id < 0) return h
            if (tfp[h] == fp) {
                var same = true
                for (w in 0 until W) if (masks[id * W + w] != m[o + w]) { same = false; break }
                if (same) return h
            }
            if (++h == tcap) h = 0
        }
    }

    private var hashA = 0
    private var hashB = 0
    private fun nodeHash(id: Int) {
        var a = 0
        var b = 0
        lettersOf(id) { c -> a = a xor keyA[c]; b = b xor keyB[c] }
        hashA = a; hashB = b and 0x1FFFFF
    }

    private fun tablePut(s: Int, id: Int, a: Int, b: Int) { tid[s] = id; tfp[s] = fingerprint(a, b) }

    private fun tableGrow() {
        val old = tid
        tableInit(ceil(tcap * 1.5).toInt())
        for (id in old) if (id >= 0) { nodeHash(id); val a = hashA; val b = hashB; tablePut(slotOf(a, b, masks, id * W), id, a, b) }
    }

    // ---------------------------------------------------------------- множество переходов
    private fun pairInit(c: Int) { pcap = c; pscale = c / TWO32; pu = IntArray(c) { -1 }; pd = IntArray(c); pcount = 0 }

    private fun pairAdd(u: Int, d: Int, side: Int) {
        if (pcount >= PAIR_LOAD * pcap) {
            val ou = pu
            val od = pd
            pairInit(ceil(pcap * 1.5).toInt())
            for (h in ou.indices) if (ou[h] != -1) pairAdd(ou[h] and ID_MASK, od[h], ou[h] ushr ID_BITS)
        }
        var h = slot(mix(u, d), pscale)
        while (pu[h] != -1) {
            if ((pu[h] and ID_MASK) == u && pd[h] == d) { pu[h] = pu[h] or (side shl ID_BITS); return }
            if (++h == pcap) h = 0
        }
        pu[h] = u or (side shl ID_BITS); pd[h] = d; pcount++
    }

    /** Переходы — в CSR «нижний → верхние»; верхние в строке по возрастанию номера. */
    private fun pairsToUp() {
        val byOff = IntArray(N + 1)
        for (h in 0 until pcap) if (pu[h] != -1) byOff[(pu[h] and ID_MASK) + 1]++
        for (x in 0 until N) byOff[x + 1] += byOff[x]
        val byDown = IntArray(byOff[N])
        val bySide = IntArray(byOff[N])
        run {
            val fill = byOff.copyOf(N)
            for (h in 0 until pcap) if (pu[h] != -1) {
                val e = fill[pu[h] and ID_MASK]++
                byDown[e] = pd[h]; bySide[e] = pu[h] ushr ID_BITS
            }
        }
        pu = IntArray(0); pd = IntArray(0)
        upOff = IntArray(N + 1)
        for (d in byDown) upOff[d + 1]++
        for (x in 0 until N) upOff[x + 1] += upOff[x]
        upAdj = IntArray(upOff[N])
        val fill = upOff.copyOf(N)
        for (u in 0 until N) for (e in byOff[u] until byOff[u + 1]) upAdj[fill[byDown[e]]++] = u or (bySide[e] shl ID_BITS)
    }

    // ---------------------------------------------------------------- проход по тексту
    // mode: LEARN — узлы и все переходы; COUNT — только узлы (первый из двух проходов); KEPT — переходы между
    // оставшимися и нижний (второй из двух проходов).
    private fun sweep(mode: Int) {
        val G = 3 * L
        val counts = IntArray(G * A)
        val a = LongArray(G)
        val b = LongArray(G)
        // Текст читается курсорами: у каждого окна свой для левого и для правого края (окна сдвигаются по одному символу).
        val ca = Array(G) { Cursor(source, 0) }
        val cb = Array(G) { Cursor(source, 0) }
        val h1 = IntArray(G)
        val h2 = IntArray(G)
        val mask = IntArray(G * W)
        val distinct = IntArray(G)
        val dirty = BooleanArray(G) { true }
        val gid = IntArray(G) { -1 }
        val lastUp = IntArray(G) { -1 }
        val lastDown = IntArray(G) { -2 }
        val learnMode = mode == LEARN
        val countMode = mode != KEPT
        for (i in 0L until n) {
            for (side in 0..2) {
                val sideBit = 1 shl side
                var ps = -1L
                var pe = -1L
                var down = -1
                for (lv in 0 until L) {
                    val g = side * L + lv
                    val base = g * A
                    var start = i + rangeL[g]
                    var end = i + rangeR[g] + 1
                    if (start < 0) start = 0
                    if (end > n) end = n
                    while (b[g] < end) {
                        val c = cb[g].next(); b[g]++
                        if (counts[base + c]++ == 0) {
                            h1[g] = h1[g] xor keyA[c]; h2[g] = h2[g] xor keyB[c]
                            mask[g * W + (c shr 5)] = mask[g * W + (c shr 5)] xor (1 shl (c and 31)); distinct[g]++; dirty[g] = true
                        }
                    }
                    while (a[g] < start) {
                        val c = ca[g].next(); a[g]++
                        if (--counts[base + c] == 0) {
                            h1[g] = h1[g] xor keyA[c]; h2[g] = h2[g] xor keyB[c]
                            mask[g * W + (c shr 5)] = mask[g * W + (c shr 5)] xor (1 shl (c and 31)); distinct[g]--; dirty[g] = true
                        }
                    }
                    if (start == ps && end == pe) continue  // то же окно, что у нижнего слоя, — не детектор
                    ps = start; pe = end
                    var id = gid[g]
                    if (dirty[g]) {
                        val ka = h1[g]
                        val kb = h2[g] and 0x1FFFFF
                        val s = slotOf(ka, kb, mask, g * W)
                        id = tid[s]
                        if (id < 0) {
                            if (!countMode) throw IllegalStateException("набор не найден во втором проходе")
                            if (N == cap) allocate(ceil(cap * 1.5).toInt())
                            id = N++
                            tablePut(s, id, ka, kb)
                            for (w in 0 until W) masks[id * W + w] = mask[g * W + w]
                            size[id] = distinct[g]; level[id] = lv.toByte()
                            if (N > LOAD * tcap) tableGrow()
                        }
                        gid[g] = id; dirty[g] = false
                    }
                    if (countMode) {
                        if (lv < level[id]) level[id] = lv.toByte()
                        sides[id] = (sides[id].toInt() or sideBit).toByte()
                        if (seenAt[id] != i) { seenAt[id] = i; used[id]++ }
                        if (!learnMode) continue
                    } else if (used[id] < k) continue  // забытый — в цепочке его нет
                    if (id == down) continue  // тот же набор, что у нижнего, — тот же узел
                    if (down >= 0) {
                        if (lastUp[g] != id || lastDown[g] != down) {
                            pairAdd(id, down, sideBit); lastUp[g] = id; lastDown[g] = down
                            if (!learnMode) { val was = lowerOf[id]; if (was < 0 || size[down] > size[was]) lowerOf[id] = down }
                        }
                    } else {
                        start1[id] = (start1[id].toInt() or sideBit).toByte()
                        if (!learnMode && lowerOf[id] == -2) lowerOf[id] = -1
                    }
                    down = id
                }
            }
        }
    }

    private fun begin() {
        N = 0; cap = 0
        masks = IntArray(0); size = IntArray(0); used = IntArray(0); level = ByteArray(0); sides = ByteArray(0)
        seenAt = LongArray(0); start1 = ByteArray(0); lowerOf = IntArray(0)
        allocate(1 shl 16)  // только широкие окна — узлов немного, массивы растут
        tableInit(1 shl 17)
    }

    private fun learn() {
        begin()
        pairInit(1 shl 18)  // только широкие окна — переходов немного, множество растёт
        sweep(LEARN)
        tid = IntArray(0); tfp = ShortArray(0); trim(); pairsToUp(); source = ArraySource(IntArray(0))
    }

    private fun twoPasses() {
        begin()
        sweep(COUNT)
        start1 = ByteArray(cap); lowerOf = IntArray(cap) { -2 }
        pairInit(1 shl 18)
        sweep(KEPT)
        tid = IntArray(0); tfp = ShortArray(0); trim(); lowerOf = lowerOf.copyOf(N); pairsToUp(); source = ArraySource(IntArray(0))
    }

    // ---------------------------------------------------------------- мост: обход вверх через забытые узлы
    // Из узла x (маска сторон) вверх: оставшийся верхний — f(u) (каждый один раз); забытый проходится насквозь, но только
    // по переходам тех же сторон. f вернул false — обход прекращается.
    private val GIVEN = 8
    private val bridgeStack = IntList()
    private val bridgeMask = IntList()
    private var stamp = IntArray(0)
    private var bridgeSeen = ByteArray(0)
    private var stampNow = 0

    private fun bridgeInit() { stamp = IntArray(N) { -1 }; bridgeSeen = ByteArray(N); stampNow = 0 }

    private inline fun bridgedUppers(x: Int, mask: Int, f: (Int) -> Boolean) {
        stampNow++
        bridgeStack.clear(); bridgeMask.clear(); bridgeStack.add(x); bridgeMask.add(mask)
        while (bridgeStack.size > 0) {
            val y = bridgeStack.pop()
            val m = bridgeMask.pop()
            for (e in upOff[y] until upOff[y + 1]) {
                val packed = upAdj[e]
                val s = (packed ushr ID_BITS) and m
                if (s == 0) continue
                val u = packed and ID_MASK
                val seen = if (stamp[u] == stampNow) bridgeSeen[u].toInt() else 0
                if (used[u] >= k) {
                    if ((seen and GIVEN) != 0) continue
                    stamp[u] = stampNow; bridgeSeen[u] = GIVEN.toByte()
                    if (!f(u)) return
                } else {
                    val fresh = s and seen.inv()
                    if (fresh == 0) continue
                    stamp[u] = stampNow; bridgeSeen[u] = (seen or fresh).toByte()
                    bridgeStack.add(u); bridgeMask.add(fresh)
                }
            }
        }
    }

    // ---------------------------------------------------------------- чистка
    private fun prune(): Map<String, Any?> {
        val firstOf = ByteArray(N)
        bridgeInit()
        var nodes = 0
        var transitions = 0
        if (learned) {
            lowerOf = IntArray(N) { -1 }
            for (z in 0 until N) {
                if (used[z] >= k) {
                    nodes++
                    if (start1[z].toInt() != 0) firstOf[z] = 1
                    bridgedUppers(z, ALL_SIDES) { u ->
                        transitions++
                        val l = lowerOf[u]
                        if (l < 0 || size[z] > size[l] || (size[z] == size[l] && unsigned(mix(z, u)) > unsigned(mix(l, u)))) lowerOf[u] = z
                        true
                    }
                } else if (start1[z].toInt() != 0) bridgedUppers(z, start1[z].toInt()) { u -> firstOf[u] = 1; true }
            }
        } else {
            for (z in 0 until N) if (used[z] >= k) { nodes++; if (start1[z].toInt() != 0) firstOf[z] = 1 }
            transitions = upAdj.size
        }
        entryOff = IntArray(A + 1)
        for (id in 0 until N) if (firstOf[id].toInt() != 0 && used[id] >= k) lettersOf(id) { c -> entryOff[c + 1]++ }
        for (c in 0 until A) entryOff[c + 1] += entryOff[c]
        entryAdj = IntArray(entryOff[A])
        run {
            val fill = entryOff.copyOf(A)
            for (id in 0 until N) if (firstOf[id].toInt() != 0 && used[id] >= k) lettersOf(id) { c -> entryAdj[fill[c]++] = id }
        }
        var letters = 0L
        var links = 0
        for (id in 0 until N) {
            if (used[id] < k) continue
            val d = lowerOf[id]
            letters += size[id] - (if (d >= 0) size[d] else 0)
            if (d >= 0) links++
        }
        return linkedMapOf(
            "k" to k, "nodes" to nodes, "forgotten" to N - nodes, "letters" to letters, "links" to links, "total" to N,
            "transitions" to transitions, "entries" to entryAdj.size, "learned" to learned,
        )
    }

    private fun nodeInfo(id: Int): Map<String, Any?> {
        val letters = IntList()
        lettersOf(id) { c -> letters.add(c) }
        return linkedMapOf(
            "id" to id, "used" to used[id], "kept" to (used[id] >= k), "level" to level[id].toInt(),
            "sides" to (sides[id].toInt() and 0xFF), "letters" to letters.toIntArray(), "lower" to lowerOf[id],
        )
    }

    // ---------------------------------------------------------------- поиск без таблицы
    private var mark = IntArray(0)
    private var markNow = 0
    private val heapId = IntList()
    private var heapCos = DoubleArray(16)

    private fun heapPush(id: Int, c: Double) {
        heapId.add(id)
        if (heapCos.size < heapId.data.size) heapCos = heapCos.copyOf(heapId.data.size)
        var i = heapId.size - 1
        heapCos[i] = c
        while (i > 0) {
            val p = (i - 1) shr 1
            if (heapCos[p] >= heapCos[i]) break
            swap(p, i); i = p
        }
    }

    private fun swap(x: Int, y: Int) {
        val d = heapId.data
        val ti = d[x]; d[x] = d[y]; d[y] = ti
        val tc = heapCos[x]; heapCos[x] = heapCos[y]; heapCos[y] = tc
    }

    private fun heapPop(): Int {
        val d = heapId.data
        val id = d[0]
        val end = heapId.size - 1
        d[0] = d[end]; heapCos[0] = heapCos[end]; heapId.size = end
        var i = 0
        while (true) {
            val l = 2 * i + 1
            val r = l + 1
            var m = i
            if (l < heapId.size && heapCos[l] > heapCos[m]) m = l
            if (r < heapId.size && heapCos[r] > heapCos[m]) m = r
            if (m == i) break
            swap(m, i); i = m
        }
        return id
    }

    /** Оставшиеся верхние x по возрастанию номера — f(u); f вернул false — обход прекращается. */
    private val collected = IntList()
    private inline fun uppersOf(x: Int, f: (Int) -> Boolean) {
        var direct = true
        for (e in upOff[x] until upOff[x + 1]) if (used[upAdj[e] and ID_MASK] < k) { direct = false; break }
        if (direct) {
            for (e in upOff[x] until upOff[x + 1]) if (!f(upAdj[e] and ID_MASK)) return
            return
        }
        collected.clear()
        bridgedUppers(x, ALL_SIDES) { u -> collected.add(u); true }
        val sorted = collected.toIntArray()
        sorted.sort()
        for (u in sorted) if (!f(u)) return
    }

    /** Поиск: c0 — символ позиции, sides — наборы букв окон по сторонам снизу вверх. */
    fun query(c0: Int, sideLetters: List<List<IntArray>>): SetsAnswer {
        if (mark.size < N) mark = IntArray(N)
        val q = IntArray(W)
        val results = ArrayList<List<WindowAnswer>>()
        val shown = LinkedHashMap<Int, Map<String, Any?>>()
        var checksTotal = 0
        for (list in sideLetters) {
            var cur = -1
            var alt = -1  // cur — последний точный узел цепочки; alt — найденный после него по близости (не ниже TAU)
            val out = ArrayList<WindowAnswer>()
            for (letters in list) {
                q.fill(0)
                var known = true
                for (c in letters) { if (c < A) q[c shr 5] = q[c shr 5] or (1 shl (c and 31)) else known = false }
                val qsize = letters.size
                fun same(id: Int): Boolean {
                    if (!known || size[id] != qsize) return false
                    for (w in 0 until W) if (masks[id * W + w] != q[w]) return false
                    return true
                }
                fun cosine(id: Int): Double {
                    var inter = 0
                    for (w in 0 until W) inter += Integer.bitCount(q[w] and masks[id * W + w])
                    return inter / sqrt((qsize * size[id]).toDouble())
                }
                markNow++
                val candidates = IntList()
                fun take(x: Int): Boolean {
                    if (x >= 0 && used[x] >= k && mark[x] != markNow) { mark[x] = markNow; candidates.add(x) }
                    return true
                }
                // Точного узла в цепочке ещё нет — входы по букве позиции.
                if (cur < 0 && c0 >= 0 && c0 < A) for (e in entryOff[c0] until entryOff[c0 + 1]) take(entryAdj[e])
                for (y in intArrayOf(cur, alt)) if (y >= 0) { take(y); uppersOf(y) { u -> take(u) } }
                var checks = candidates.size
                var found = -1
                for (i in 0 until candidates.size) { val x = candidates[i]; if (same(x)) { found = x; break } }
                if (found >= 0) { cur = found; alt = -1; out.add(WindowAnswer(found, 1.0, true, checks)); checksTotal += checks; continue }
                // Нет точного: «лучший первым» по близости, не больше FALLBACK вычислений.
                markNow++
                heapId.clear()
                var evals = 0
                var best = -1
                var bestCos = -1.0
                fun visit(x: Int): Boolean {
                    if (x < 0 || used[x] < k || mark[x] == markNow) return true
                    mark[x] = markNow
                    val c = cosine(x)
                    evals++
                    if (c > bestCos) { bestCos = c; best = x }
                    heapPush(x, c)
                    return evals < FALLBACK
                }
                for (i in 0 until candidates.size) visit(candidates[i])
                while (heapId.size > 0 && evals < FALLBACK && bestCos < 1 - 1e-12) {
                    val x = heapPop()
                    uppersOf(x) { u -> visit(u) }
                    visit(lowerOf[x])
                }
                checks += evals; checksTotal += checks
                if (best >= 0 && bestCos >= 1 - 1e-12) { cur = best; alt = -1; out.add(WindowAnswer(best, 1.0, true, checks)); continue }
                if (bestCos >= TAU) alt = best
                out.add(WindowAnswer(best, max(0.0, bestCos), false, checks))
            }
            results.add(out)
        }
        for (out in results) for (r in out) if (r.id >= 0 && (r.exact || r.cos >= TAU)) {
            var x = r.id
            while (x >= 0 && !shown.containsKey(x)) { shown[x] = nodeInfo(x); x = lowerOf[x] }
        }
        return SetsAnswer(results, ArrayList(shown.values), checksTotal)
    }

    /** Обучение: text, symbols (строки символов — для хешей), ranges — только широкие окна; twoPasses — для сверки. */
    fun build(text: IntArray, symbols: List<String>, ranges: Array<IntArray>, k: Int, twoPasses: Boolean = false): Map<String, Any?> =
        buildStream(ArraySource(text), symbols, ranges, k, twoPasses)

    /** То же обучение, текст — из source (читается последовательно, весь в памяти не нужен). */
    fun buildStream(source: SymbolSource, symbols: List<String>, ranges: Array<IntArray>, k: Int, twoPasses: Boolean = false): Map<String, Any?> {
        this.k = k; this.source = source; n = source.n; A = symbols.size; W = max(1, (A + 31) / 32)
        keyA = IntArray(A) { hash32("a/" + symbols[it]) }
        keyB = IntArray(A) { hash32("b/" + symbols[it]) }
        L = ranges.size / 3
        rangeL = IntArray(ranges.size) { ranges[it][0] }
        rangeR = IntArray(ranges.size) { ranges[it][1] }
        learned = k <= 2 && !twoPasses
        if (learned) learn() else twoPasses()
        return prune()
    }

    /** Массивы памяти (как dump страницы). */
    fun dump(): Map<String, Any?> {
        val entries = ArrayList<IntArray>()
        for (c in 0 until A) entries.add(entryAdj.copyOfRange(entryOff[c], entryOff[c + 1]))
        val kept = IntList()
        if (learned) { for (z in 0 until N) if (used[z] >= k) bridgedUppers(z, ALL_SIDES) { u -> kept.add(u); kept.add(z); true } }
        else for (d in 0 until N) for (e in upOff[d] until upOff[d + 1]) { kept.add(upAdj[e] and ID_MASK); kept.add(d) }
        return linkedMapOf(
            "N" to N, "W" to W, "k" to k, "learned" to learned,
            "masks" to LongArray(masks.size) { unsigned(masks[it]) }, "size" to size, "used" to used,
            "level" to IntArray(level.size) { level[it].toInt() }, "sides" to IntArray(sides.size) { sides[it].toInt() and 0xFF },
            "start1" to IntArray(start1.size) { start1[it].toInt() and 0xFF }, "upOff" to upOff, "upAdj" to upAdj,
            "lowerOf" to lowerOf, "entries" to entries, "kept" to kept.toIntArray(),
        )
    }

    fun bytes(): Long = (masks.size + size.size + used.size + upOff.size + upAdj.size + lowerOf.size + entryOff.size + entryAdj.size) * 4L +
        level.size + sides.size + start1.size

    companion object {
        private const val LEARN = 0
        private const val COUNT = 1
        private const val KEPT = 2
    }
}
