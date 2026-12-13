@file:Suppress("PropertyName", "LocalVariableName", "PrivatePropertyName")

package damp.text.detectors

import kotlin.math.max
import kotlin.math.min

// Сжатая без потерь память кусков (версия 26): те же ответы, что у ChunksMemory, узлы перенумерованы.
//
// Что заменено ссылками и местом в порядке:
//   • узлы слоя перенумерованы по (первая часть, used по убыванию, прежний номер): узлы с одной первой частью стоят
//     подряд, и в этом же порядке их перебирает поиск ближайшего — индекс по первой части и точный индекс (поиск узла
//     по частям) не нужны: группа ищется двоичным поиском, узел в ней — по остальным частям;
//   • часть — номер внутри слоя ниже, ровно в нужное число бит (слой 3 книги — 19 бит вместо 32);
//   • индекс по последней части — перестановка узлов слоя (порядок поиска ближайшего), те же биты, без смещений:
//     группа — двоичным поиском;
//   • слой узла — из его номера (узлы слоя подряд), признак C — один бит;
//   • used (сколько раз встречен) поиску не нужен — хранится отдельно и сжато, только для рисунка (keepUsed).
// Поиск — тот же алгоритм, что у ChunksMemory (близость, ближайший, классы окон).

/** Целые фиксированной ширины (в битах) подряд. */
class PackedInts(val size: Int, val width: Int) {
    private val data = LongArray(((size.toLong() * width + 63) / 64).toInt() + 1)
    private val mask = if (width >= 63) -1L else (1L shl width) - 1

    operator fun get(i: Int): Int {
        val bit = i.toLong() * width
        val w = (bit ushr 6).toInt()
        val o = (bit and 63).toInt()
        var v = data[w] ushr o
        if (o + width > 64) v = v or (data[w + 1] shl (64 - o))
        return (v and mask).toInt()
    }

    operator fun set(i: Int, value: Int) {
        val bit = i.toLong() * width
        val w = (bit ushr 6).toInt()
        val o = (bit and 63).toInt()
        val v = value.toLong() and mask
        data[w] = (data[w] and (mask shl o).inv()) or (v shl o)
        if (o + width > 64) {
            val hi = o + width - 64
            data[w + 1] = (data[w + 1] and ((1L shl hi) - 1).inv()) or (v ushr (64 - o))
        }
    }

    val bytes: Long get() = data.size * 8L
}

/** Бит на число значений 0 … count − 1 (не меньше 1). */
fun bitsFor(count: Long): Int = if (count <= 1) 1 else 64 - java.lang.Long.numberOfLeadingZeros(count - 1)

class CompactChunks private constructor(
    private val A: Int, val k: Int, private val TAU: Double, private val NEAR: Int, private val L: Int, private val sizeL: IntArray,
    private val CS: IntArray, private val LENC: IntArray, private val O1: IntArray, private val M: IntArray, private val MC: IntArray,
    private val fast: Boolean, val reach: Int, val maxTier: Int, private val letterUsed: IntArray,
    private val start: IntArray, private val stride: IntArray, private val parts: Array<PackedInts>, private val nlOrder: Array<PackedInts>,
    private val cBits: LongArray, private val usedPacked: PackedInts?,
    /** Прежний номер узла (для сверки; в объём памяти не входит). */
    val oldOf: IntArray,
) {
    private val BUDGET = 200000
    val N: Int get() = start[maxTier + 1]

    /** Байт памяти поиска (без used) и used отдельно. */
    val bytes: Long get() = letterUsed.size * 4L + start.size * 4L + parts.sumOf { it.bytes } + nlOrder.sumOf { it.bytes } + cBits.size * 8L
    val usedBytes: Long get() = usedPacked?.bytes ?: 0L

    private fun tierOf(x: Int): Int {
        if (x < A) return -1
        var t = 0
        while (x >= start[t + 1]) t++
        return t
    }
    private fun isC(x: Int): Boolean = (cBits[x ushr 6] ushr (x and 63)) and 1L != 0L
    private fun partOf(x: Int, t: Int, j: Int): Int = parts[t][(x - start[t]) * stride[t] + j] + (if (t == 0) 0 else start[t - 1])
    private fun lenOf(x: Int, t: Int): Int = if (x < A) 1 else if (isC(x)) LENC[t] else sizeL[t]
    private fun mOf(x: Int, t: Int): Int = if (isC(x)) MC[t] else M[t]
    fun usedOf(x: Int): Int = if (x < A) letterUsed[x] else usedPacked?.get(x - A) ?: -1

    /** Первый узел слоя t с первой частью ≥ a (узлы с первой частью a идут от него подряд, в порядке поиска ближайшего). */
    private fun firstFrom(t: Int, a: Int): Int {
        var lo = start[t]
        var hi = start[t + 1]
        while (lo < hi) { val m = (lo + hi) ushr 1; if (partOf(m, t, 0) < a) lo = m + 1 else hi = m }
        return lo
    }

    private fun lastNode(t: Int, i: Int): Int = start[t] + nlOrder[t][i]

    private fun lastOf(x: Int, t: Int): Int = partOf(x, t, mOf(x, t) - 1)

    /** Первое место в перестановке по последней части слоя t с последней частью ≥ b. */
    private fun lastFrom(t: Int, b: Int): Int {
        var lo = 0
        var hi = start[t + 1] - start[t]
        while (lo < hi) { val m = (lo + hi) ushr 1; if (lastOf(lastNode(t, m), t) < b) lo = m + 1 else hi = m }
        return lo
    }

    private fun partsOf(rows: List<IntArray>, t: Int, s: Int, e: Int, buf: IntArray): Int {
        val sz = if (t == 0) 1 else sizeL[t - 1]
        val row = rows[t]
        var m = 0
        var p = s + sz - 1
        while (true) {
            val id = row[p]
            if (id < 0) return -1
            buf[m++] = id
            if (p >= e - 1) break
            p = min(p + sz, e - 1)
        }
        return m
    }

    /** Узел слоя t длины ln из частей q[0 … m); −1 — нет. */
    private fun find(q: IntArray, m: Int, ln: Int, t: Int, g: IntArray): Int {
        if (t < 0 || t > maxTier || q[0] < 0 || m < 2) return -1
        val end = start[t + 1]
        var x = firstFrom(t, q[0])
        while (x < end && partOf(x, t, 0) == q[0]) {
            val y = x++
            if (lenOf(y, t) != ln || mOf(y, t) != m || partOf(y, t, 1) != q[1]) continue
            var same = true
            for (j in 2 until m) if (partOf(y, t, j) != q[j]) { same = false; break }
            if (same) return y
        }
        return -1
    }

    private fun tierOfLen(ln: Int): Int {
        var u = -1
        var x = 0
        while (x < L && sizeL[x] < ln) { u = x; x++ }
        return u + 1
    }

    // ---------------------------------------------------------------- близость и ближайший (как ChunksMemory.Scan)
    inner class Scan {
        private var simCount = 0
        private var R: List<IntArray> = emptyList()
        private var TX = IntArray(0)
        private val vis = IntArray(max(1, NEAR))
        private val g = IntArray(2)
        var nearId = -1
        var nearSim = 0.0
        var nearChecks = 0

        private fun innerSim(x: Int, tx: Int, s: Int, need: Double): Double {
            if (++simCount > BUDGET) return 0.0
            if (x < A) return if (TX[s] == x) 1.0 else 0.0
            if (R[tx + 1][s + sizeL[tx] - 1] == x) return 1.0
            val sz = CS[tx]
            val total = 2 * sz
            val nh0 = (need * total - sz) / sz
            val v0 = innerSim(partOf(x, tx, 0), tx - 1, s, nh0)
            if (v0 < nh0 - 1e-12) return 0.0
            val score = v0 * sz
            val nh1 = (need * total - score) / sz
            val v1 = innerSim(partOf(x, tx, 1), tx - 1, s + O1[tx], nh1)
            if (v1 < nh1 - 1e-12) return 0.0
            return (score + v1 * sz) / total
        }

        private fun innerSimG(x: Int, tx: Int, s: Int, need: Double): Double {
            if (++simCount > BUDGET) return 0.0
            if (x < A) return if (TX[s] == x) 1.0 else 0.0
            val ln = sizeL[tx]
            if (R[tx + 1][s + ln - 1] == x) return 1.0
            val sz = CS[tx]
            val m = M[tx]
            val total = m * sz
            var score = 0.0
            for (j in 0 until m) {
                val nh = (need * total - score - (m - j - 1) * sz) / sz
                val v = innerSimG(partOf(x, tx, j), tx - 1, s + min(j * sz, ln - sz), nh)
                if (v < nh - 1e-12) return 0.0
                score += v * sz
            }
            return score / total
        }

        private fun topSimG(x: Int, isC: Int, t: Int, s: Int, e: Int, need: Double): Double {
            if (++simCount > BUDGET) return 0.0
            if (isC == 0 && R[t + 1][e - 1] == x) return 1.0
            val sz = CS[t]
            val m = if (isC != 0) MC[t] else M[t]
            val total = m * sz
            val ln = e - s
            var score = 0.0
            for (j in 0 until m) {
                val nh = (need * total - score - (m - j - 1) * sz) / sz
                val v = innerSimG(partOf(x, t, j), t - 1, s + min(j * sz, ln - sz), nh)
                if (v < nh - 1e-12) return 0.0
                score += v * sz
            }
            return score / total
        }

        private fun topSim(x: Int, isC: Int, t: Int, s: Int, e: Int, need: Double): Double {
            if (++simCount > BUDGET) return 0.0
            if (isC == 0 && R[t + 1][e - 1] == x) return 1.0
            val sz = CS[t]
            val total = 2 * sz
            val ln = e - s
            val nh0 = (need * total - sz) / sz
            val v0 = innerSim(partOf(x, t, 0), t - 1, s, nh0)
            if (v0 < nh0 - 1e-12) return 0.0
            val score = v0 * sz
            val nh1 = (need * total - score) / sz
            val v1 = innerSim(partOf(x, t, 1), t - 1, s + min(sz, ln - sz), nh1)
            if (v1 < nh1 - 1e-12) return 0.0
            return (score + v1 * sz) / total
        }

        fun nearest(t: Int, s: Int, e: Int, ln: Int, rows: List<IntArray>, txt: IntArray) {
            val sz = CS[t]
            val a = rows[t][s + sz - 1]
            val b = rows[t][e - 1]
            R = rows; TX = txt; simCount = 0
            val want = if (ln == sizeL[t]) 0 else if (ln == LENC[t]) 1 else -1
            var best = -1
            var bestSim = 0.0
            var checks = 0
            var nv = 0
            if (want >= 0 && t <= maxTier) {
                for (side in 0..1) {
                    val key = if (side == 0) a else b
                    if (key < 0) continue
                    // Первые NEAR узлов группы (порядок поиска ближайшего): подряд, пока часть — та же.
                    val i0 = if (side == 0) firstFrom(t, key) else lastFrom(t, key)
                    val limit = if (side == 0) start[t + 1] else start[t + 1] - start[t]
                    val i1 = min(limit, i0 + NEAR)
                    for (i in i0 until i1) {
                        val x = if (side == 0) i else lastNode(t, i)
                        if ((if (side == 0) partOf(x, t, 0) else lastOf(x, t)) != key) break
                        if ((if (isC(x)) 1 else 0) != want) continue
                        if (side == 0) vis[nv++] = x
                        else if (partOf(x, t, 0) == a) {
                            var d = false
                            for (q in 0 until nv) if (vis[q] == x) { d = true; break }
                            if (d) continue
                        }
                        checks++
                        val need = if (bestSim > TAU) bestSim else TAU
                        val v = if (fast) topSim(x, want, t, s, e, need) else topSimG(x, want, t, s, e, need)
                        if (v > bestSim) { bestSim = v; best = x }
                    }
                }
            }
            nearId = if (bestSim >= TAU) best else -1
            nearSim = bestSim
            nearChecks = checks + simCount
        }
    }

    // ---------------------------------------------------------------- поиск (как ChunksMemory.query)
    fun query(ctx: IntArray, offset: Int, sides: List<List<IntArray>>): ChunksAnswer {
        val m = ctx.size
        val letters = IntArray(m)
        for (q in 0 until m) { val c = ctx[q]; letters[q] = if (c >= 0 && c < A && letterUsed[c] >= k) c else -1 }
        val rows = ArrayList<IntArray>()
        rows.add(letters)
        val sims = ArrayList<FloatArray>()
        val buf = IntArray(4096)
        val g = IntArray(2)
        val scan = Scan()
        var checksTotal = 0
        for (t in 0..maxTier) {
            val ln = sizeL[t]
            val row = IntArray(m) { -1 }
            val sim = FloatArray(m)
            rows.add(row); sims.add(sim)
            for (q in ln - 1 until m) {
                val c = partsOf(rows, t, q - ln + 1, q + 1, buf)
                val id = if (c >= 0) find(buf, c, ln, t, g) else -1
                if (id >= 0) { row[q] = id; sim[q] = 1f; checksTotal++; continue }
                scan.nearest(t, q - ln + 1, q + 1, ln, rows, ctx)
                row[q] = scan.nearId; sim[q] = scan.nearSim.toFloat(); checksTotal += scan.nearChecks
            }
        }
        val results = sides.map { list ->
            list.map { w ->
                val s0 = w[0]
                val e0 = w[1]
                val s = s0 - offset
                val e = e0 - offset
                val ln = e0 - s0
                if (s < 0 || e > m || ln > reach) return@map WindowAnswer(-1, 0.0, false, 0)
                if (ln == 1) {
                    val id = letters[s]
                    return@map if (id >= 0) WindowAnswer(id, 1.0, true, 1) else WindowAnswer(-1, 0.0, false, 1)
                }
                val t = tierOfLen(ln)
                if (t > maxTier) return@map WindowAnswer(-1, 0.0, false, 0)
                if (ln == sizeL[t]) {
                    val id = rows[t + 1][e - 1]
                    val v = sims[t][e - 1]
                    return@map WindowAnswer(id, v.toDouble(), id >= 0 && v == 1f, 1)
                }
                val c = partsOf(rows, t, s, e, buf)
                val id = if (c >= 0) find(buf, c, ln, t, g) else -1
                if (id >= 0) return@map WindowAnswer(id, 1.0, true, 1)
                scan.nearest(t, s, e, ln, rows, ctx)
                checksTotal += scan.nearChecks
                WindowAnswer(scan.nearId, scan.nearSim, false, scan.nearChecks)
            }
        }
        val shown = LinkedHashMap<Int, Map<String, Any?>>()
        val lettersMemo = HashMap<Int, IntArray>()
        fun lettersOf(x: Int): IntArray {
            if (x < A) return intArrayOf(x)
            lettersMemo[x]?.let { return it }
            val t = tierOf(x)
            val set = LinkedHashSet<Int>()
            for (j in 0 until mOf(x, t)) for (c in lettersOf(partOf(x, t, j))) set.add(c)
            val v = set.toIntArray()
            v.sort()
            lettersMemo[x] = v
            return v
        }
        fun info(x: Int): Map<String, Any?> {
            val t = tierOf(x)
            return linkedMapOf(
                "id" to x, "used" to usedOf(x), "kept" to true, "level" to max(0, t), "sides" to (if (x < A) 2 else if (isC(x)) 2 else 5),
                "letters" to lettersOf(x), "parts" to (if (x < A) IntArray(0) else IntArray(mOf(x, t)) { partOf(x, t, it) }),
                "chunk" to textOf(x, 80), "length" to lenOf(x, t),
            )
        }
        for (list in results) for (r in list) if (r.id >= 0 && (r.exact || r.cos >= TAU) && !shown.containsKey(r.id)) shown[r.id] = info(r.id)
        for (x in ArrayList(shown.values)) for (p in x["parts"] as IntArray) if (!shown.containsKey(p)) shown[p] = info(p)
        return ChunksAnswer(results, ArrayList(shown.values), checksTotal)
    }

    private fun textOf(x: Int, limit: Int): List<Int?> {
        val size = min(limit, lenOf(x, tierOf(x)))
        val out = arrayOfNulls<Int>(size)
        fun fill(y: Int, base: Int) {
            if (base >= limit) return
            if (y < A) { if (base < size) out[base] = y; return }
            val t = tierOf(y)
            val sz = CS[t]
            val ly = lenOf(y, t)
            for (j in 0 until mOf(y, t)) fill(partOf(y, t, j), base + min(j * sz, ly - sz))
        }
        fill(x, 0)
        return out.asList()
    }

    /** Узел сжатой памяти по-старому: слой, C ли, части (прежние номера), used — для сверки с ChunksMemory. */
    fun describeOld(x: Int): String {
        val t = tierOf(x)
        val ps = IntArray(mOf(x, t)) { val p = partOf(x, t, it); if (p < A) p else oldOf[p] }
        return "$t ${isC(x)} ${ps.joinToString(",")} ${usedOf(x)}"
    }

    companion object {
        internal fun of(r: ChunksMemory.Raw, keepUsed: Boolean): CompactChunks {
            val A = r.A
            val tiers = r.maxTier + 1
            // Узлы слоя t в прежних номерах — подряд (обучение добавляет слой за слоем).
            val start = IntArray(tiers + 1)
            start[0] = A
            for (t in 0 until tiers) {
                var e = start[t]
                while (e < r.N && (r.T[e].toInt() and 63) == t) e++
                start[t + 1] = e
            }
            check(start[tiers] == r.N) { "узлы слоёв не подряд" }
            val tierM = IntArray(tiers) { if (r.fast) 2 else maxOf(r.M[it], r.MC[it]) }
            val newOf = IntArray(r.N) { if (it < A) it else -1 }
            val oldOf = IntArray(r.N) { if (it < A) it else -1 }
            val parts = arrayOfNulls<PackedInts>(tiers)
            val nlOrder = arrayOfNulls<PackedInts>(tiers)
            val cBits = LongArray((r.N + 63) / 64 + 1)
            val usedPacked = if (keepUsed) {
                var maxUsed = 0
                for (x in A until r.N) maxUsed = maxOf(maxUsed, r.used[x])
                PackedInts(r.N - A, bitsFor(maxUsed + 1L))
            } else null
            val mOld = { x: Int -> if ((r.T[x].toInt() and 64) != 0) r.MC[r.T[x].toInt() and 63] else r.M[r.T[x].toInt() and 63] }
            for (t in 0 until tiers) {
                val s0 = start[t]
                val count = start[t + 1] - s0
                val lower = if (t == 0) A else start[t] - start[t - 1]
                val lowerStart = if (t == 0) 0 else start[t - 1]
                val olds = IntArray(count) { s0 + it }
                // Порядок поиска ближайшего: used по убыванию, затем прежний номер; группы — по первой части (новый номер).
                stableSort(olds, 0, count) { a, b ->
                    val fa = newOf[r.P[r.S * a]]
                    val fb = newOf[r.P[r.S * b]]
                    if (fa != fb) fa.compareTo(fb) else if (r.used[a] != r.used[b]) r.used[b].compareTo(r.used[a]) else a.compareTo(b)
                }
                for (i in 0 until count) { newOf[olds[i]] = s0 + i; oldOf[s0 + i] = olds[i] }
                val pk = PackedInts(count * tierM[t], bitsFor(lower.toLong()))
                for (i in 0 until count) {
                    val x = olds[i]
                    for (j in 0 until mOld(x)) pk[i * tierM[t] + j] = newOf[r.P[r.S * x + j]] - lowerStart
                    if ((r.T[x].toInt() and 64) != 0) { val y = s0 + i; cBits[y ushr 6] = cBits[y ushr 6] or (1L shl (y and 63)) }
                    usedPacked?.set(s0 + i - A, r.used[x])
                }
                parts[t] = pk
                // Перестановка по последней части: (последняя часть, used по убыванию, прежний номер).
                val byLast = IntArray(count) { it }
                stableSort(byLast, 0, count) { a, b ->
                    val xa = olds[a]
                    val xb = olds[b]
                    val la = newOf[r.P[r.S * xa + mOld(xa) - 1]]
                    val lb = newOf[r.P[r.S * xb + mOld(xb) - 1]]
                    if (la != lb) la.compareTo(lb) else if (r.used[xa] != r.used[xb]) r.used[xb].compareTo(r.used[xa]) else xa.compareTo(xb)
                }
                val nl = PackedInts(count, bitsFor(count.toLong()))
                for (i in 0 until count) nl[i] = byLast[i]
                nlOrder[t] = nl
            }
            val letterUsed = r.used.copyOf(A)
            @Suppress("UNCHECKED_CAST")
            return CompactChunks(
                A, r.k, r.tau, r.near, r.L, r.sizeL, r.CS, r.LENC, r.O1, r.M, r.MC, r.fast, r.reach, r.maxTier, letterUsed,
                start, tierM, parts as Array<PackedInts>, nlOrder as Array<PackedInts>, cBits, usedPacked, oldOf,
            )
        }
    }
}
