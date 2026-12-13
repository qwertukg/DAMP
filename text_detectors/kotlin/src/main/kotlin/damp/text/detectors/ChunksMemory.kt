@file:Suppress("PropertyName", "LocalVariableName", "PrivatePropertyName")

package damp.text.detectors

import java.util.concurrent.Callable
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.max
import kotlin.math.min

// Память кусков (версия 25, быстрый и компактный код версии 26) — перенос chunksMemory страницы
// text_detectors/detectors-encoding-26.html; имена — как там. Устройство — docs/DETECTORS_ENCODING.md, «Объединение похожих
// кусков — версия 25» и «Две памяти — версия 26».
//
// Узел слоя t — кусок текста по порядку: части — окна L слоя t − 1 (слой 0 — буквы), при «Авто» две части. У каждого окна
// L — класс: узел, которым его видит следующий слой (узел частей или ближайший узел слоя не ниже TAU). Узлы 0 … A − 1 —
// буквы, дальше куски: used — сколько раз встречен, T — слой (+64 у кусков C), P — части с шагом S.

class TierStats(val t: Int, val width: Int, val candidates: Long, val keptL: Int, val keptC: Int) {
    var exactL = 0L
    var nearL = 0L
    var noneL = 0L
    /** Сколько повторяющихся кусков стали ссылками на близкие узлы (версия 27). */
    var merged = 0L
    fun json(): Map<String, Any?> = linkedMapOf(
        "t" to t, "width" to width, "candidates" to candidates, "keptL" to keptL, "keptC" to keptC,
        "exactL" to exactL, "nearL" to nearL, "noneL" to noneL, "merged" to merged,
    )
}

/** Ответ на окно: узел (−1 — нет), близость, найден ли точно, проверок. */
class WindowAnswer(val id: Int, val cos: Double, val exact: Boolean, val checks: Int) {
    fun json(): Map<String, Any?> = linkedMapOf("id" to id, "cos" to cos, "exact" to exact, "checks" to checks)
}

class ChunksAnswer(val results: List<List<WindowAnswer>>, val nodes: List<Map<String, Any?>>, val checks: Int)

private val TIMING = System.getenv("DETECTORS_TIMING") == "1"

class ChunksMemory {
    private var TAU = 0.75
    private var NEAR = 32
    private val BUDGET = 200000
    private val LOAD = 0.7
    private var text = IntArray(0)
    private var n = 0
    var A = 0; private set
    private var L = 0
    private var wL = IntArray(0)
    private var sizeL = IntArray(0)
    var k = 2; private set
    var N = 0; private set
    private var cap = 0
    var used = IntArray(0); private set
    private var T = ByteArray(0)
    private var P = IntArray(0)
    private var CS = IntArray(0)
    private var LENC = IntArray(0)
    private var O1 = IntArray(0)
    private var M = IntArray(0)
    private var MC = IntArray(0)
    private var S = 2
    private var fast = true
    private var nfLo = 0
    private var nfSpan = 0
    private var nlLo = 0
    private var nlSpan = 0
    private var nfOff = IntArray(1)
    private var nfAdj = IntArray(0)
    private var nlOff = IntArray(1)
    private var nlAdj = IntArray(0)
    private var firstAdj = IntArray(0)
    var reach = 1; private set
    var maxTier = -1; private set
    var perTier = ArrayList<TierStats>(); private set
    private var candidatesTotal = 0L
    var keptRows: List<IntArray>? = null; private set
    private var keepClasses = false
    /**
     * Ссылки вместо близких узлов (версия 27): 80 — база (совпадает ≥ 80 % букв на своих местах), 0 — нет (версия 26);
     * опыты: 1 — отличие в одну букву, 2 — ≥ 90 %, 3 — ≥ 75 %, 50…99 — ≥ столько процентов.
     */
    private var merge = 80
    /** Буквы узлов L прошлого слоя: content[(узел − contentStart) · длина + q] — для правила близких. */
    private var content = IntArray(0)
    private var contentStart = 0
    /** Потоков обучения; direct — прямой путь (один поток, близкие — по строковым ключам): эталон быстрого. */
    private var threads = 1
    private var direct = false

    val tau: Double get() = TAU

    private fun allocate(c: Int) {
        used = used.copyOf(c); T = T.copyOf(c); P = P.copyOf(c * S); cap = c
    }

    private fun lenOf(x: Int): Int = if (x < A) 1 else { val t = T[x].toInt(); if (t >= 64) LENC[t - 64] else sizeL[t] }
    private fun tierOf(x: Int): Int = if (x < A) -1 else (T[x].toInt() and 63)
    private fun mOf(x: Int): Int { val t = T[x].toInt(); return if (t >= 64) MC[t - 64] else M[t] }

    // ---------------------------------------------------------------- общее для обучения и поиска
    /** Классы частей окна [s, e) слоя t → buf; −1 — у какой-то части класса нет. */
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

    // Счёт близости и ближайшего узла — свой у каждого потока (свои метки и счётчики); узлы и индексы — общие, только чтение.
    inner class Scan {
        // Близость: доля букв на своих местах; часть, чей класс в тексте — та же часть узла, совпала целиком. Не меньше need —
        // иначе 0. simCount — число шагов (не больше BUDGET на поиск).
        private var simCount = 0
        private var R: List<IntArray> = emptyList()
        private var TX = IntArray(0)

        private fun innerSim(x: Int, s: Int, need: Double): Double {
            if (++simCount > BUDGET) return 0.0
            if (x < A) return if (TX[s] == x) 1.0 else 0.0
            val tx = T[x].toInt()
            if (R[tx + 1][s + sizeL[tx] - 1] == x) return 1.0
            val sz = CS[tx]
            val total = 2 * sz
            val nh0 = (need * total - sz) / sz
            val v0 = innerSim(P[2 * x], s, nh0)
            if (v0 < nh0 - 1e-12) return 0.0
            val score = v0 * sz
            val nh1 = (need * total - score) / sz
            val v1 = innerSim(P[2 * x + 1], s + O1[tx], nh1)
            if (v1 < nh1 - 1e-12) return 0.0
            return (score + v1 * sz) / total
        }

        private fun innerSimG(x: Int, s: Int, need: Double): Double {
            if (++simCount > BUDGET) return 0.0
            if (x < A) return if (TX[s] == x) 1.0 else 0.0
            val tx = T[x].toInt()
            val ln = sizeL[tx]
            if (R[tx + 1][s + ln - 1] == x) return 1.0
            val sz = CS[tx]
            val m = M[tx]
            val total = m * sz
            var score = 0.0
            for (j in 0 until m) {
                val nh = (need * total - score - (m - j - 1) * sz) / sz
                val v = innerSimG(P[S * x + j], s + min(j * sz, ln - sz), nh)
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
                val v = innerSimG(P[S * x + j], s + min(j * sz, ln - sz), nh)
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
            val v0 = innerSim(P[2 * x], s, nh0)
            if (v0 < nh0 - 1e-12) return 0.0
            val score = v0 * sz
            val nh1 = (need * total - score) / sz
            val v1 = innerSim(P[2 * x + 1], s + min(sz, ln - sz), nh1)
            if (v1 < nh1 - 1e-12) return 0.0
            return (score + v1 * sz) / total
        }

        // Ближайший узел длины ln к куску [s, e) слоя t → nearId (или −1), nearSim, nearChecks.
        var nearId = -1
        var nearSim = 0.0
        var nearChecks = 0
        private val vis = IntArray(max(1, NEAR))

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
            if (want >= 0) {
                for (side in 0..1) {
                    val key = if (side == 0) a else b
                    if (key < 0) continue
                    val kk = key - (if (side == 0) nfLo else nlLo)
                    if (kk < 0 || kk >= (if (side == 0) nfSpan else nlSpan)) continue
                    val off = if (side == 0) nfOff else nlOff
                    val adj = if (side == 0) nfAdj else nlAdj
                    val i1 = min(off[kk + 1], off[kk] + NEAR)
                    for (i in off[kk] until i1) {
                        val ev = adj[i]
                        if ((ev and 1) != want) continue
                        val x = ev shr 1
                        if (side == 0) vis[nv++] = x
                        else if (P[S * x] == a) {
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

    // ---------------------------------------------------------------- обучение по слоям
    /** Обучение: text — номера символов, symbols — их число (A), ranges — окна (по сторонам L, C, R). */
    fun build(text: IntArray, alphabet: Int, ranges: Array<IntArray>, k: Int, tau: Double? = null, near: Int? = null, keepClasses: Boolean = false,
              merge: Int = 80, threads: Int = max(1, Runtime.getRuntime().availableProcessors() - 2), direct: Boolean = false) {
        this.merge = merge
        this.threads = threads
        this.direct = direct
        this.k = k; this.text = text; n = text.size; A = alphabet
        L = ranges.size / 3
        wL = IntArray(L) { -ranges[it][0] }
        sizeL = IntArray(L) { wL[it] + 1 }
        TAU = tau ?: 0.75
        NEAR = near ?: 32
        this.keepClasses = keepClasses
        buildLayers()
        this.text = IntArray(0)
    }

    /** Устройство слоёв: размер части, длина куска C, сдвиг второй части, число частей кусков L и C, шаг пула S. */
    private fun setupShape() {
        CS = IntArray(L); LENC = IntArray(L); O1 = IntArray(L); M = IntArray(L); MC = IntArray(L); S = 2
        for (t in 0 until L) {
            val sz = if (t == 0) 1 else sizeL[t - 1]
            val lenC = wL[t]
            CS[t] = sz
            LENC[t] = if (lenC >= 2) 2 * ((lenC - 1) shr 1) + 1 else -2
            O1[t] = min(sz, sizeL[t] - sz)
            if (sizeL[t] <= sz || (lenC >= 2 && LENC[t] <= sz)) throw IllegalArgumentException("слой $t: окно не шире части")
            M[t] = (sizeL[t] + sz - 1) / sz
            MC[t] = if (lenC >= 2) (LENC[t] + sz - 1) / sz else 0
            S = max(S, max(M[t], MC[t]))
        }
        fast = S == 2
    }

    private fun buildLayers() {
        val pool = if (!direct && threads > 1) Executors.newFixedThreadPool(threads) else null
        try { buildLayers(pool) } finally { pool?.shutdown() }
    }

    private fun buildLayers(pool: java.util.concurrent.ExecutorService?) {
        setupShape()
        used = IntArray(0); T = ByteArray(0); P = IntArray(0)
        allocate(max(4096, 2 * A))
        for (c in 0 until A) { used[c] = 0; T[c] = -1 }
        N = A
        for (i in 0 until n) used[text[i]]++
        val letterRow = IntArray(n)
        for (i in 0 until n) letterRow[i] = if (used[text[i]] >= k) text[i] else -1
        val rows = ArrayList<IntArray>()
        rows.add(letterRow)
        perTier = ArrayList(); maxTier = -1; reach = 1; candidatesTotal = 0
        content = IntArray(0); contentStart = 0
        // Кандидаты слоя (общие для слоёв): части, счёт · 2 + 1 у C-кусков; таблица открытой адресации с отпечатком.
        var ccap = 1 shl 16
        var c0 = IntArray(ccap)
        var c1 = IntArray(ccap)
        var cInfo = IntArray(ccap)
        var tId = IntArray(1 shl 17)
        var tFp = ShortArray(1 shl 17)
        var cP = if (fast) IntArray(0) else IntArray(ccap * S)
        val pbuf = IntArray(S)
        val candL = IntArray(n)
        for (t in 0 until L) {
            val sz = CS[t]
            val lenL = sizeL[t]
            val lenC = wL[t]
            val row = rows[t]
            var cc = 0
            var tcap = 1 shl 17
            var tscale = tcap / TWO32
            var hA = 0
            var hFp = 0
            tId.fill(-1, 0, tcap)
            fun hashOf(p0: Int, p1: Int, f: Int) {
                var a = (p0 * 0x9E3779B1.toInt()) xor ((p1 or (f shl 30)) * 0x85EBCA77.toInt())
                a = a xor (a ushr 15); a *= 0x2C1B3C6D; a = a xor (a ushr 12); a *= 0x297A2D39; a = a xor (a ushr 15)
                hA = a; hFp = a and 0xFFFF
            }
            fun rehash() {
                tcap *= 2; tscale = tcap / TWO32
                if (tId.size < tcap) { tId = IntArray(tcap); tFp = ShortArray(tcap) }
                tId.fill(-1, 0, tcap)
                for (x in 0 until cc) {
                    hashOf(c0[x], c1[x], cInfo[x] and 1)
                    var h = slot(hA, tscale)
                    while (tId[h] >= 0) if (++h == tcap) h = 0
                    tId[h] = x; tFp[h] = hFp.toShort()
                }
            }
            fun candidate(p0: Int, p1: Int, f: Int): Int {
                hashOf(p0, p1, f)
                val fp = hFp.toShort()
                var h = slot(hA, tscale)
                while (true) {
                    val x = tId[h]
                    if (x < 0) break
                    if (tFp[h] == fp && c0[x] == p0 && c1[x] == p1 && (cInfo[x] and 1) == f) return x
                    if (++h == tcap) h = 0
                }
                if (cc == ccap) {
                    ccap *= 2
                    c0 = c0.copyOf(ccap); c1 = c1.copyOf(ccap); cInfo = cInfo.copyOf(ccap)
                }
                val x = cc++
                c0[x] = p0; c1[x] = p1; cInfo[x] = f
                tId[h] = x; tFp[h] = fp
                if (cc > LOAD * tcap) rehash()
                return x
            }
            val mL = M[t]
            val mC = MC[t]
            fun hashG(m: Int, f: Int) {
                var a = (m * 0x9E3779B1.toInt()) xor (f shl 30)
                for (j in 0 until m) { a = (a xor pbuf[j]) * 0x85EBCA77.toInt(); a = a xor (a ushr 13) }
                a = a xor (a ushr 15); a *= 0x2C1B3C6D; a = a xor (a ushr 12); a *= 0x297A2D39; a = a xor (a ushr 15)
                hA = a; hFp = a and 0xFFFF
            }
            fun rehashG() {
                tcap *= 2; tscale = tcap / TWO32
                if (tId.size < tcap) { tId = IntArray(tcap); tFp = ShortArray(tcap) }
                tId.fill(-1, 0, tcap)
                for (x in 0 until cc) {
                    val f = cInfo[x] and 1
                    val m = if (f != 0) mC else mL
                    for (j in 0 until m) pbuf[j] = cP[x * S + j]
                    hashG(m, f)
                    var h = slot(hA, tscale)
                    while (tId[h] >= 0) if (++h == tcap) h = 0
                    tId[h] = x; tFp[h] = hFp.toShort()
                }
            }
            fun candidateG(m: Int, f: Int): Int {
                hashG(m, f)
                val fp = hFp.toShort()
                var h = slot(hA, tscale)
                while (true) {
                    val x = tId[h]
                    if (x < 0) break
                    if (tFp[h] == fp && (cInfo[x] and 1) == f) {
                        var same = true
                        val o = x * S
                        for (j in 0 until m) if (cP[o + j] != pbuf[j]) { same = false; break }
                        if (same) return x
                    }
                    if (++h == tcap) h = 0
                }
                if (cc == ccap) {
                    ccap *= 2
                    cP = cP.copyOf(ccap * S)
                    cInfo = cInfo.copyOf(ccap)
                }
                val x = cc++
                for (j in 0 until m) cP[x * S + j] = pbuf[j]
                cInfo[x] = f
                tId[h] = x; tFp[h] = fp
                if (cc > LOAD * tcap) rehashG()
                return x
            }
            // Части окна [s, e) слоя t в pbuf (классы окон слоя ниже); false — у какой-то нет класса.
            fun gather(s0: Int, e0: Int, m: Int): Boolean {
                for (j in 0 until m - 1) { val id = row[s0 + sz - 1 + j * sz]; if (id < 0) return false; pbuf[j] = id }
                val id = row[e0 - 1]
                if (id < 0) return false
                pbuf[m - 1] = id
                return true
            }
            val tm0 = System.nanoTime()
            candL.fill(-1)
            if (!fast) {
                for (p in lenL - 1 until n) {
                    if (!gather(p - lenL + 1, p + 1, mL)) continue
                    val x = candidateG(mL, 0); cInfo[x] += 2; candL[p] = x
                }
                if (lenC >= 2) {
                    val h = (lenC - 1) shr 1
                    var c = h
                    while (c + h < n) {
                        if (gather(c - h, c + h + 1, mC)) { val x = candidateG(mC, 1); cInfo[x] += 2 }
                        c++
                    }
                }
            } else {
                for (p in lenL - 1 until n) {
                    val p0 = row[p - lenL + sz]
                    val p1 = row[p]
                    if (p0 < 0 || p1 < 0) continue
                    val x = candidate(p0, p1, 0); cInfo[x] += 2; candL[p] = x
                }
                if (lenC >= 2) {
                    val h = (lenC - 1) shr 1
                    var c = h
                    while (c + h < n) {
                        val p0 = row[c - h + sz - 1]
                        val p1 = row[c + h]
                        if (p0 >= 0 && p1 >= 0) { val x = candidate(p0, p1, 1); cInfo[x] += 2 }
                        c++
                    }
                }
            }
            if (tId.size > (1 shl 17)) { tId = IntArray(1 shl 17); tFp = ShortArray(1 shl 17) }
            // Ссылки вместо близких узлов (версия 27): повторяющийся кусок, у которого не меньше merge % букв на своих местах
            // совпадает с более частым, уже ставшим узлом куском того же слоя и вида, узлом не становится.
            val tm1 = System.nanoTime()
            var mergedHere = 0L
            val skip = if (merge > 0) {
                val order = IntList()
                for (x in 0 until cc) if ((cInfo[x] shr 1) >= k) order.add(x)
                val sorted = order.toIntArray()
                stableSort(sorted, 0, sorted.size) { a, b -> val ca = cInfo[a] shr 1; val cb = cInfo[b] shr 1; if (ca != cb) cb.compareTo(ca) else a.compareTo(b) }
                val cc0 = c0
                val cc1 = c1
                val ccP = cP
                val ci = cInfo
                val r = closeSkip(t, sorted, cc, { x -> ci[x] and 1 }, { x, j -> if (fast) (if (j == 0) cc0[x] else cc1[x]) else ccP[x * S + j] }, pool)
                mergedHere = r.second
                r.first
            } else null
            val tm2 = System.nanoTime()
            val keptId = IntArray(cc) { -1 }
            val tierStart = N
            var keptL = 0
            var keptC = 0
            for (x in 0 until cc) {
                val cn = cInfo[x] shr 1
                val f = cInfo[x] and 1
                if (cn < k || (skip != null && skip[x])) continue
                if (N == cap) allocate(cap * 2)
                val id = N++
                used[id] = cn; T[id] = (t + (f shl 6)).toByte()
                if (fast) { P[2 * id] = c0[x]; P[2 * id + 1] = c1[x] } else {
                    val m = if (f != 0) mC else mL
                    for (j in 0 until m) P[S * id + j] = cP[x * S + j]
                }
                keptId[x] = id
                if (f == 0) keptL++ else keptC++
            }
            candidatesTotal += cc
            if (keptL + keptC > 0) { maxTier = t; reach = max(reach, max(if (keptL > 0) lenL else 0, if (keptC > 0) lenC else 0)) }
            val stats = TierStats(t, wL[t], cc.toLong(), keptL, keptC)
            stats.merged = mergedHere
            perTier.add(stats)
            if (keptL == 0) break  // нет окон L — частей для следующего слоя нет
            if (merge > 0) nextContent(t, tierStart)
            val tm3 = System.nanoTime()
            nearIndexes(tierStart)
            val cur = IntArray(n) { -1 }
            rows.add(cur)
            // Класс окна зависит только от текста окна, узлов слоя и классов слоёв ниже — окна считаются в нескольких потоках.
            val from0 = lenL - 1
            fun classes(a0: Int, a1: Int): LongArray {
                val scan = Scan()
                val c = LongArray(3)
                for (p in a0 until a1) {
                    val x = candL[p]
                    if (x >= 0 && keptId[x] >= 0) { cur[p] = keptId[x]; c[0]++; continue }
                    scan.nearest(t, p - lenL + 1, p + 1, lenL, rows, text)
                    cur[p] = scan.nearId
                    if (scan.nearId >= 0) c[1]++ else c[2]++
                }
                return c
            }
            val parts = ArrayList<LongArray>()
            if (pool == null || n - from0 < 1 shl 14) { if (from0 < n) parts.add(classes(from0, n)) }
            else {
                val step = max(1 shl 12, (n - from0 + threads * 16 - 1) / (threads * 16))
                val tasks = ArrayList<java.util.concurrent.Future<LongArray>>()
                var a0 = from0
                while (a0 < n) { val a = a0; val b = min(n, a0 + step); tasks.add(pool.submit(Callable { classes(a, b) })); a0 = b }
                for (f in tasks) parts.add(f.get())
            }
            for (c in parts) { stats.exactL += c[0]; stats.nearL += c[1]; stats.noneL += c[2] }
            stats.noneL += min(n, lenL - 1)  // окна у начала текста обрезаны — не детекторы
            if (TIMING) System.err.println(String.format("слой %d: счёт %.2f с, близкие %.2f с, узлы %.2f с, классы %.2f с (точно %d, ближайший %d, нет %d)",
                t, (tm1 - tm0) / 1e9, (tm2 - tm1) / 1e9, (tm3 - tm2) / 1e9, (System.nanoTime() - tm3) / 1e9, stats.exactL, stats.nearL, stats.noneL))
        }
        used = used.copyOf(N); T = T.copyOf(N); P = P.copyOf(S * N); cap = N
        nearIndexes(A)
        exactIndex()
        keptRows = if (keepClasses) rows else null
    }

    // ---------------------------------------------------------------- ссылки вместо близких узлов (версия 27)
    /**
     * Какие повторяющиеся куски слоя t не становятся узлами. order — куски (встречены не реже k раз) от частых к редким, при
     * равенстве — по первому появлению; flag(x) — C ли кусок, part(x, j) — его части. Кусок, у которого не меньше merge %
     * букв на своих местах совпадает с уже ставшим узлом куском того же слоя и вида (в том числе все буквы), — ссылка: его
     * окна получат класс как прочие окна (ближайший узел). Близкий ищется по частям букв: при отличии не больше чем в d
     * букв хотя бы одна из d + 1 частей совпадает точно (ключ — сама часть, без хеша); на часть проверяется не больше
     * 256 узлов (64 у порогов от 0.9 и «одной буквы»), затем — отличие по всем буквам. Итог — флаги и число ссылок.
     */
    private fun closeSkip(t: Int, order: IntArray, total: Int, flag: (Int) -> Int, part: (Int, Int) -> Int,
                          pool: java.util.concurrent.ExecutorService?): Pair<BooleanArray, Long> =
        if (direct) closeSkipDirect(t, order, total, flag, part) else closeSkipFast(t, order, total, flag, part, pool)

    /** Прямой путь правила близких (эталон быстрого [closeSkipFast]): ключ части — строка. */
    private fun closeSkipDirect(t: Int, order: IntArray, total: Int, flag: (Int) -> Int, part: (Int, Int) -> Int): Pair<BooleanArray, Long> {
        val lenL = sizeL[t]
        val sz = CS[t]
        val pct = when (merge) { 2 -> 90; 3 -> 75; else -> merge }
        val cap = if (merge == 1 || pct >= 90) 64 else 256
        val skipped = BooleanArray(total)
        val index = HashMap<String, IntList>()
        val storeOff = IntArray(total) { -1 }
        val store = IntList(1 shl 16)
        val buf = IntArray(max(lenL, max(LENC[t], 1)))
        val sb = StringBuilder()
        fun key(f: Int, ln: Int, seg: Int, a: Int, b: Int): String {
            sb.setLength(0); sb.append(f).append(':').append(ln).append(':').append(seg).append(':')
            for (q in a until b) sb.append(buf[q]).append(',')
            return sb.toString()
        }
        var count = 0L
        for (x in order) {
            val f = flag(x)
            val ln = if (f == 1) LENC[t] else lenL
            val m = if (fast) 2 else if (f == 1) MC[t] else M[t]
            for (j in 0 until m) {
                val p = part(x, j)
                val base = min(j * sz, ln - sz)
                if (t == 0) buf[base] = p else content.copyInto(buf, base, (p - contentStart) * sz, (p - contentStart) * sz + sz)
            }
            val d = if (merge == 1) (if (ln >= 3) 1 else 0) else ln * (100 - pct) / 100
            if (d > 0) {
                var found = false
                var seg = 0
                while (seg <= d && !found) {
                    val list = index[key(f, ln, seg, seg * ln / (d + 1), (seg + 1) * ln / (d + 1))]
                    if (list != null) {
                        for (i in 0 until min(list.size, cap)) {
                            val o = storeOff[list[i]]
                            var diff = 0
                            for (q in 0 until ln) if (store[o + q] != buf[q]) { diff++; if (diff > d) break }
                            if (if (merge == 1) diff == 1 else diff <= d) { found = true; break }
                        }
                    }
                    seg++
                }
                if (found) { skipped[x] = true; count++; continue }
            }
            storeOff[x] = store.size
            for (q in 0 until ln) store.add(buf[q])
            if (d > 0) for (sg in 0..d) index.getOrPut(key(f, ln, sg, sg * ln / (d + 1), (sg + 1) * ln / (d + 1))) { IntList(4) }.add(x)
        }
        return Pair(skipped, count)
    }

    /**
     * Быстрый путь правила близких — тот же результат, что [closeSkipDirect]: буквы кусков и ключи их частей считаются
     * заранее (в нескольких потоках); часть ищется в таблице открытой адресации по 64-битному хешу, совпадение части
     * сверяется по буквам (корзина — ровно одна часть, как строковый ключ); у корзины хранятся только первые cap узлов —
     * дальше прямой путь их и не смотрит.
     */
    private fun closeSkipFast(t: Int, order: IntArray, total: Int, flag: (Int) -> Int, part: (Int, Int) -> Int,
                              pool: java.util.concurrent.ExecutorService?): Pair<BooleanArray, Long> {
        val lenL = sizeL[t]
        val sz = CS[t]
        val pct = when (merge) { 2 -> 90; 3 -> 75; else -> merge }
        val cap = if (merge == 1 || pct >= 90) 64 else 256
        val cnt = order.size
        val fl = IntArray(cnt) { flag(order[it]) }
        val lnOf = IntArray(cnt) { if (fl[it] == 1) LENC[t] else lenL }
        val dOf = IntArray(cnt) { val ln = lnOf[it]; if (merge == 1) (if (ln >= 3) 1 else 0) else ln * (100 - pct) / 100 }
        val off = LongArray(cnt + 1)
        val segOff = IntArray(cnt + 1)
        for (i in 0 until cnt) { off[i + 1] = off[i] + lnOf[i]; segOff[i + 1] = segOff[i] + (if (dOf[i] > 0) dOf[i] + 1 else 0) }
        if (off[cnt] > Int.MAX_VALUE) throw IllegalStateException("слой $t: букв кусков ${off[cnt]} — больше Int")
        val letters = IntArray(off[cnt].toInt())
        val hashes = LongArray(segOff[cnt])
        // Буквы куска по 4 в 64-битном слове (номер символа < 2^16): несовпавшие буквы — за одну операцию на 4 буквы.
        val packed = A <= 65536
        val words = IntArray(cnt) { if (packed) (lnOf[it] + 3) / 4 else 0 }
        val wOff = LongArray(cnt + 1)
        for (i in 0 until cnt) wOff[i + 1] = wOff[i] + words[i]
        if (wOff[cnt] > Int.MAX_VALUE) throw IllegalStateException("слой $t: слов букв ${wOff[cnt]} — больше Int")
        val pk = LongArray(wOff[cnt].toInt())
        fun segHash(i: Int, seg: Int): Long {
            val ln = lnOf[i]
            val d = dOf[i]
            val a = seg * ln / (d + 1)
            val b = (seg + 1) * ln / (d + 1)
            var h = (fl[i].toLong() * -7046029254386353131L) xor (seg.toLong() shl 40) xor ln.toLong()
            val o = off[i].toInt()
            for (q in a until b) h = (h xor letters[o + q].toLong()) * 0x100000001B3L
            h = h xor (h ushr 29); h *= -4658895280553007687L; h = h xor (h ushr 32)
            return h
        }
        fun prepare(i0: Int, i1: Int) {
            for (i in i0 until i1) {
                val x = order[i]
                val ln = lnOf[i]
                val o = off[i].toInt()
                val m = if (fast) 2 else if (fl[i] == 1) MC[t] else M[t]
                for (j in 0 until m) {
                    val p = part(x, j)
                    val base = min(j * sz, ln - sz)
                    if (t == 0) letters[o + base] = p else content.copyInto(letters, o + base, (p - contentStart) * sz, (p - contentStart) * sz + sz)
                }
                if (dOf[i] > 0) for (seg in 0..dOf[i]) hashes[segOff[i] + seg] = segHash(i, seg)
                if (packed) {
                    val w0 = wOff[i].toInt()
                    for (q in 0 until ln) pk[w0 + (q shr 2)] = pk[w0 + (q shr 2)] or (letters[o + q].toLong() shl ((q and 3) * 16))
                }
            }
        }
        if (pool == null || cnt < 1 shl 14) prepare(0, cnt)
        else {
            val step = (cnt + threads * 8 - 1) / (threads * 8)
            val tasks = ArrayList<java.util.concurrent.Future<*>>()
            var a0 = 0
            while (a0 < cnt) { val a = a0; val b = min(cnt, a0 + step); tasks.add(pool.submit { prepare(a, b) }); a0 = b }
            for (f in tasks) f.get()
        }
        // Корзины: хеш, часть (номер), кусок-образец (сверка букв), голова / хвост / число узлов; узлы корзины — списком.
        var bCap = 1 shl 16
        var bKey = LongArray(bCap)
        var bSeg = IntArray(bCap)
        var bRep = IntArray(bCap) { -1 }
        var bHead = IntArray(bCap)
        var bTail = IntArray(bCap)
        var bCount = IntArray(bCap)
        var bFirst = IntArray(bCap)  // первый узел корзины, добавленный в пачке bChunk
        var bChunk = IntArray(bCap)
        var buckets = 0
        val eMember = IntList(1 shl 16)
        val eNext = IntList(1 shl 16)
        fun sameSeg(r: Int, i: Int, seg: Int): Boolean {
            if (fl[r] != fl[i]) return false
            val ln = lnOf[i]
            val d = dOf[i]
            val a = seg * ln / (d + 1)
            val b = (seg + 1) * ln / (d + 1)
            val orr = off[r].toInt()
            val oi = off[i].toInt()
            for (q in a until b) if (letters[orr + q] != letters[oi + q]) return false
            return true
        }
        fun findBucket(h: Long, i: Int, seg: Int): Int {
            var slot = (h xor (h ushr 31)).toInt() and (bCap - 1)
            while (bRep[slot] >= 0) {
                if (bKey[slot] == h && bSeg[slot] == seg && sameSeg(bRep[slot], i, seg)) return slot
                slot = (slot + 1) and (bCap - 1)
            }
            return -1 - slot
        }
        fun grow() {
            val oKey = bKey; val oSeg = bSeg; val oRep = bRep; val oHead = bHead; val oTail = bTail; val oCount = bCount; val oFirst = bFirst; val oChunk = bChunk
            bCap *= 2
            bKey = LongArray(bCap); bSeg = IntArray(bCap); bRep = IntArray(bCap) { -1 }; bHead = IntArray(bCap); bTail = IntArray(bCap); bCount = IntArray(bCap)
            bFirst = IntArray(bCap); bChunk = IntArray(bCap)
            for (o in oRep.indices) if (oRep[o] >= 0) {
                var slot = (oKey[o] xor (oKey[o] ushr 31)).toInt() and (bCap - 1)
                while (bRep[slot] >= 0) slot = (slot + 1) and (bCap - 1)
                bKey[slot] = oKey[o]; bSeg[slot] = oSeg[o]; bRep[slot] = oRep[o]; bHead[slot] = oHead[o]; bTail[slot] = oTail[o]; bCount[slot] = oCount[o]
                bFirst[slot] = oFirst[o]; bChunk[slot] = oChunk[o]
            }
        }
        val skipped = BooleanArray(total)
        var count = 0L
        val checked = IntArray(cnt) { -1 }  // узел уже сравнивался с этим куском (через другую часть)
        val lanes = 0x7FFF7FFF7FFF7FFFL
        val high = -0x7FFF7FFF7FFF8000L  // 0x8000800080008000
        fun close(i: Int, j: Int): Boolean {
            val d = dOf[i]
            var diff = 0
            if (packed) {
                val wi = wOff[i].toInt()
                val wj = wOff[j].toInt()
                for (w in 0 until words[i]) {
                    val x = pk[wi + w] xor pk[wj + w]
                    if (x != 0L) { diff += java.lang.Long.bitCount((((x and lanes) + lanes) or x) and high); if (diff > d) return false }
                }
            } else {
                val oi = off[i].toInt()
                val oj = off[j].toInt()
                for (q in 0 until lnOf[i]) if (letters[oj + q] != letters[oi + q]) { diff++; if (diff > d) return false }
            }
            return if (merge == 1) diff == 1 else diff <= d
        }
        // Узлы корзины, начиная с элемента e (по порядку добавления): есть ли среди них близкий к куску i.
        fun scan(i: Int, e0: Int, b: Int): Boolean {
            var e = e0
            while (e >= 0) {
                val j = eMember[e]
                if (checked[j] != i) { checked[j] = i; if (close(i, j)) return true }
                e = eNext[e]
            }
            return false
        }
        // Куски — пачками. Сначала (в нескольких потоках) — с узлами, созданными до пачки: списки корзин растут только с
        // конца, и прямой путь смотрит их первые cap узлов, поэтому найденный здесь близкий нашёлся бы и им. Затем по
        // порядку — с узлами, созданными в этой пачке раньше куска (у корзины — только те, что попали в её первые cap).
        val chunk = 1 shl 13
        val foundBefore = BooleanArray(chunk)
        var chunkId = 0
        var start = 0
        while (start < cnt) {
            val end = min(cnt, start + chunk)
            chunkId++
            java.util.Arrays.fill(foundBefore, false)
            fun before(i0: Int, i1: Int) {
                for (i in i0 until i1) {
                    val d = dOf[i]
                    if (d <= 0) continue
                    for (seg in 0..d) {
                        val b = findBucket(hashes[segOff[i] + seg], i, seg)
                        if (b >= 0 && scan(i, bHead[b], b)) { foundBefore[i - start] = true; break }
                    }
                }
            }
            if (pool == null || end - start < 512) before(start, end)
            else {
                val step = (end - start + threads * 4 - 1) / (threads * 4)
                val tasks = ArrayList<java.util.concurrent.Future<*>>()
                var a0 = start
                while (a0 < end) { val a = a0; val b = min(end, a0 + step); tasks.add(pool.submit { before(a, b) }); a0 = b }
                for (f in tasks) f.get()
            }
            for (i in start until end) {
                val d = dOf[i]
                if (d <= 0) continue
                var found = foundBefore[i - start]
                if (!found) {
                    var seg = 0
                    while (seg <= d && !found) {
                        val b = findBucket(hashes[segOff[i] + seg], i, seg)
                        if (b >= 0 && bChunk[b] == chunkId && scan(i, bFirst[b], b)) found = true
                        seg++
                    }
                }
                if (found) { skipped[order[i]] = true; count++; continue }
                for (sg in 0..d) {
                    val h = hashes[segOff[i] + sg]
                    var b = findBucket(h, i, sg)
                    if (b < 0) {
                        if ((buckets + 1) * 2 > bCap) { grow(); b = findBucket(h, i, sg) }
                        val slot = -1 - b
                        bKey[slot] = h; bSeg[slot] = sg; bRep[slot] = i; bHead[slot] = -1; bTail[slot] = -1; bCount[slot] = 0; bChunk[slot] = 0
                        buckets++
                        b = slot
                    }
                    if (bCount[b] < cap) {
                        val e = eMember.size
                        eMember.add(i); eNext.add(-1)
                        if (bTail[b] >= 0) eNext.data[bTail[b]] = e else bHead[b] = e
                        bTail[b] = e; bCount[b]++
                        if (bChunk[b] != chunkId) { bChunk[b] = chunkId; bFirst[b] = e }
                    }
                }
            }
            start = end
        }
        return Pair(skipped, count)
    }

    /** Буквы новых узлов L слоя t (узлы tierStart … N − 1) — для правила близких на следующем слое. */
    private fun nextContent(t: Int, tierStart: Int) {
        val lenL = sizeL[t]
        val sz = CS[t]
        val m = if (fast) 2 else M[t]
        val next = IntArray((N - tierStart) * lenL)
        for (id in tierStart until N) {
            if (T[id].toInt() >= 64) continue
            val o = (id - tierStart) * lenL
            for (j in 0 until m) {
                val p = P[S * id + j]
                val base = min(j * sz, lenL - sz)
                if (t == 0) next[o + base] = p else content.copyInto(next, o + base, (p - contentStart) * sz, (p - contentStart) * sz + sz)
            }
        }
        content = next; contentStart = tierStart
    }

    // ---------------------------------------------------------------- потоковое обучение проходами
    /**
     * То же обучение, что [build], но текст не держится в памяти: source читается кусками, один проход на слой.
     *
     * Проход слоя t: каждый поток берёт блок позиций [B0, B1) с запасом слева (окна всех слоёв ниже и части окон слоя t)
     * и справа (половина окна C), считает классы окон слоёв ниже t по уже готовым узлам — так же, как поиск (узел частей,
     * иначе ближайший), — и считает куски слоя t: сколько раз встречен и первое место. Класс окна зависит только от текста
     * окна и узлов, поэтому блоки независимы и стыков нет. Номера узлов слоя — по первому появлению: сначала куски L (по
     * месту конца), затем куски C (по середине), как у [build]. Классы слоя t − 1 на том же проходе дают exactL / nearL /
     * noneL. Последний проход — только классы последнего слоя (для этих чисел). Результат побитно тот же, что у [build]
     * (кроме классов окон обучения — они не хранятся).
     */
    fun buildStream(source: SymbolSource, letterCounts: LongArray, ranges: Array<IntArray>, k: Int, tau: Double? = null, near: Int? = null,
                    threads: Int = max(1, Runtime.getRuntime().availableProcessors() - 2), block: Int = 1 shl 16,
                    progress: ((String) -> Unit)? = null, merge: Int = 80) {
        this.k = k; text = IntArray(0); n = 0; A = letterCounts.size; this.merge = merge; this.threads = threads; this.direct = false
        content = IntArray(0); contentStart = 0
        L = ranges.size / 3
        wL = IntArray(L) { -ranges[it][0] }
        sizeL = IntArray(L) { wL[it] + 1 }
        TAU = tau ?: 0.75
        NEAR = near ?: 32
        keepClasses = false
        keptRows = null
        setupShape()
        val total = source.n
        used = IntArray(0); T = ByteArray(0); P = IntArray(0)
        allocate(max(4096, 2 * A))
        for (c in 0 until A) {
            if (letterCounts[c] > Int.MAX_VALUE) throw IllegalStateException("символ $c встречен ${letterCounts[c]} раз — больше Int")
            used[c] = letterCounts[c].toInt(); T[c] = -1
        }
        N = A
        perTier = ArrayList(); maxTier = -1; reach = 1; candidatesTotal = 0
        val pool = Executors.newFixedThreadPool(threads)
        try {
            var t = 0
            var previous: TierStats? = null
            while (true) {
                val count = t < L
                val t0 = System.nanoTime()
                val result = streamPass(pool, threads, source, total, t, count, block)
                previous?.let {
                    it.exactL += result.exact; it.nearL += result.near; it.noneL += result.none + min(total, (sizeL[t - 1] - 1).toLong())
                }
                if (!count) { progress?.invoke(String.format("проход %d: классы слоя %d · %.1f с", t + 1, t - 1, (System.nanoTime() - t0) / 1e9)); break }
                val table = result.table!!
                val mL = if (fast) 2 else M[t]
                val mC = if (fast) 2 else MC[t]
                val order = IntList()
                for (x in 0 until table.size) if (table.cnt[x] >= k) order.add(x)
                val kept = order.toIntArray()
                val byFirst = IntComparator { a, b ->
                    val fa = table.flag[a].toInt()
                    val fb = table.flag[b].toInt()
                    if (fa != fb) fa.compareTo(fb) else table.first[a].compareTo(table.first[b])
                }
                stableSort(kept, 0, kept.size, byFirst)
                var mergedHere = 0L
                val skip = if (merge > 0) {
                    val byCount = kept.copyOf()
                    stableSort(byCount, 0, byCount.size) { a, b -> if (table.cnt[a] != table.cnt[b]) table.cnt[b].compareTo(table.cnt[a]) else byFirst.compare(a, b) }
                    val r = closeSkip(t, byCount, table.size, { x -> table.flag[x].toInt() }, { x, j -> table.parts[table.stride * x + j] }, pool)
                    mergedHere = r.second
                    r.first
                } else null
                val tierStart = N
                var keptL = 0
                var keptC = 0
                for (x in kept) {
                    if (skip != null && skip[x]) continue
                    val f = table.flag[x].toInt()
                    if (N == cap) allocate(cap * 2)
                    val id = N++
                    used[id] = table.cnt[x]; T[id] = (t + (f shl 6)).toByte()
                    val m = if (f != 0) mC else mL
                    for (j in 0 until m) P[S * id + j] = table.parts[table.stride * x + j]
                    if (f == 0) keptL++ else keptC++
                }
                candidatesTotal += table.size
                if (keptL + keptC > 0) { maxTier = t; reach = max(reach, max(if (keptL > 0) sizeL[t] else 0, if (keptC > 0) wL[t] else 0)) }
                val stats = TierStats(t, wL[t], table.size.toLong(), keptL, keptC)
                stats.merged = mergedHere
                perTier.add(stats)
                progress?.invoke(String.format("проход %d: слой %d — кандидатов %,d, узлов L %,d, C %,d · %.1f с", t + 1, t, table.size, keptL, keptC,
                    (System.nanoTime() - t0) / 1e9))
                if (keptL == 0) break  // нет окон L — частей для следующего слоя нет
                if (merge > 0) nextContent(t, tierStart)
                nearIndexes(A); exactIndex()
                previous = stats
                t++
            }
        } finally {
            pool.shutdown()
        }
        used = used.copyOf(N); T = T.copyOf(N); P = P.copyOf(S * N); cap = N
        nearIndexes(A)
        exactIndex()
    }

    /** Куски слоя: части (с шагом stride), C ли, сколько раз встречен, первое место; открытая адресация. */
    private class CandTable(val stride: Int) {
        var size = 0
        var parts = IntArray(1024 * stride)
        var flag = ByteArray(1024)
        var cnt = IntArray(1024)
        var first = LongArray(1024)
        private var slots = IntArray(4096) { -1 }
        private var mask = slots.size - 1

        private fun hash(buf: IntArray, o: Int, m: Int, f: Int): Int {
            var h = (m * 0x9E3779B1.toInt()) xor (f shl 30)
            for (j in 0 until m) { h = (h xor buf[o + j]) * 0x85EBCA77.toInt(); h = h xor (h ushr 13) }
            h = h xor (h ushr 16); h *= 0x2C1B3C6D; h = h xor (h ushr 15)
            return h
        }

        /**
         * Кусок из частей buf[o …), m частей, признак f: счёт += c, первое место — меньшее. Ключ — все stride частей
         * (после m — нули): при одном признаке f у всех кусков слоя одно число частей, так что ключ однозначен.
         */
        private val key = IntArray(stride)
        fun add(buf: IntArray, o: Int, m: Int, f: Int, pos: Long, c: Int) {
            for (j in 0 until stride) key[j] = if (j < m) buf[o + j] else 0
            var h = hash(key, 0, stride, f) and mask
            while (true) {
                val x = slots[h]
                if (x < 0) break
                if (flag[x].toInt() == f) {
                    var same = true
                    val q = stride * x
                    for (j in 0 until stride) if (parts[q + j] != key[j]) { same = false; break }
                    if (same) {
                        val s = cnt[x].toLong() + c
                        if (s > Int.MAX_VALUE) throw IllegalStateException("кусок встречен больше ${Int.MAX_VALUE} раз")
                        cnt[x] = s.toInt()
                        if (pos < first[x]) first[x] = pos
                        return
                    }
                }
                h = (h + 1) and mask
            }
            if (size == flag.size) {
                val c2 = size * 2
                parts = parts.copyOf(c2 * stride); flag = flag.copyOf(c2); cnt = cnt.copyOf(c2); first = first.copyOf(c2)
            }
            val x = size++
            for (j in 0 until stride) parts[stride * x + j] = key[j]
            flag[x] = f.toByte(); cnt[x] = c; first[x] = pos
            slots[h] = x
            if (size * 10L > slots.size * 7L) grow()
        }

        private fun grow() {
            slots = IntArray(slots.size * 2) { -1 }
            mask = slots.size - 1
            for (x in 0 until size) {
                var h = hash(parts, stride * x, stride, flag[x].toInt()) and mask
                while (slots[h] >= 0) h = (h + 1) and mask
                slots[h] = x
            }
        }

        /** Все куски другой таблицы — в эту. */
        fun addAll(o: CandTable) {
            for (x in 0 until o.size) add(o.parts, o.stride * x, stride, o.flag[x].toInt(), o.first[x], o.cnt[x])
        }
    }

    private class PassResult(val table: CandTable?, val exact: Long, val near: Long, val none: Long)

    /**
     * Проход слоя t: классы слоёв ниже t (числа exactL / nearL / noneL — у слоя t − 1) и, если count, куски слоя t.
     * Блоки раздаются потокам по очереди; таблицы потоков складываются (счёт — суммой, первое место — меньшим).
     */
    private fun streamPass(pool: java.util.concurrent.ExecutorService, threads: Int, source: SymbolSource, total: Long, t: Int, count: Boolean,
                           block: Int): PassResult {
        val below = min(t, L)
        var vEnd = 0  // с какого места в блоке верны классы слоя below (если блок не с начала текста)
        for (u in 0 until below) vEnd += sizeL[u] - 1
        val lenL = if (count) sizeL[t] else 0
        val sz = if (count) CS[t] else 1
        val lenC = if (count) wL[t] else 0
        val h = if (lenC >= 2) (lenC - 1) shr 1 else 0
        val left = vEnd + (if (count) max(lenL - sz, if (lenC >= 2) h - sz + 1 else 0) else 0)
        val blocks = (total + block - 1) / block
        val next = AtomicLong(0)
        val tasks = (0 until threads).map {
            pool.submit(Callable {
                val scan = Scan()
                val table = if (count) CandTable(S) else null
                val buf = IntArray(4096)
                var exact = 0L
                var nearN = 0L
                var none = 0L
                while (true) {
                    val b = next.getAndIncrement()
                    if (b >= blocks) break
                    val b0 = b * block
                    val b1 = min(total, b0 + block)
                    val x0 = max(0L, b0 - left)
                    val x1 = min(total, b1 + h)
                    val len = (x1 - x0).toInt()
                    val txt = IntArray(len)
                    source.read(x0, txt, 0, len)
                    val letters = IntArray(len) { val c = txt[it]; if (used[c] >= k) c else -1 }
                    val rows = ArrayList<IntArray>(below + 1)
                    rows.add(letters)
                    var vStart = 0
                    for (u in 0 until below) {
                        val lenU = sizeL[u]
                        val row = IntArray(len) { -1 }
                        rows.add(row)
                        val vNext = if (x0 == 0L) 0 else vStart + lenU - 1
                        val q0 = max(vNext.toLong(), lenU - 1 - x0).toInt()
                        val stat = u == t - 1
                        for (q in q0 until len) {
                            val c = partsOf(rows, u, q - lenU + 1, q + 1, buf)
                            val id = if (c >= 0) find(buf, c, lenU) else -1
                            val g = x0 + q
                            val counted = stat && g >= b0 && g < b1
                            if (id >= 0) { row[q] = id; if (counted) exact++; continue }
                            scan.nearest(u, q - lenU + 1, q + 1, lenU, rows, txt)
                            row[q] = scan.nearId
                            if (counted) { if (scan.nearId >= 0) nearN++ else none++ }
                        }
                        vStart = vNext
                    }
                    if (table != null) {
                        val row = rows[t]
                        val mL = if (fast) 2 else M[t]
                        val mC = if (fast) 2 else MC[t]
                        for (g in max(b0, (lenL - 1).toLong()) until b1) {
                            val q = (g - x0).toInt()
                            if (fast) {
                                val p0 = row[q - lenL + sz]
                                val p1 = row[q]
                                if (p0 < 0 || p1 < 0) continue
                                buf[0] = p0; buf[1] = p1
                                table.add(buf, 0, 2, 0, g, 1)
                            } else {
                                val c = partsOf(rows, t, q - lenL + 1, q + 1, buf)
                                if (c < 0) continue
                                check(c == mL)
                                table.add(buf, 0, mL, 0, g, 1)
                            }
                        }
                        if (lenC >= 2) {
                            for (g in max(b0, h.toLong()) until min(b1, total - h)) {
                                val q = (g - x0).toInt()
                                if (fast) {
                                    val p0 = row[q - h + sz - 1]
                                    val p1 = row[q + h]
                                    if (p0 < 0 || p1 < 0) continue
                                    buf[0] = p0; buf[1] = p1
                                    table.add(buf, 0, 2, 1, g, 1)
                                } else {
                                    val c = partsOf(rows, t, q - h, q + h + 1, buf)
                                    if (c < 0) continue
                                    check(c == mC)
                                    table.add(buf, 0, mC, 1, g, 1)
                                }
                            }
                        }
                    }
                }
                PassResult(table, exact, nearN, none)
            })
        }
        val results = tasks.map { it.get() }
        var merged: CandTable? = null
        if (count) {
            merged = CandTable(S)
            for (r in results) merged.addAll(r.table!!)
        }
        return PassResult(merged, results.sumOf { it.exact }, results.sumOf { it.near }, results.sumOf { it.none })
    }

    /** Целые по первой и по последней части — самые частые первыми; узлы from … N − 1. */
    private fun nearIndexes(from: Int) {
        var l1 = Int.MAX_VALUE
        var h1 = -1
        var l2 = Int.MAX_VALUE
        var h2 = -1
        for (x in from until N) {
            val a = P[S * x]
            val b = P[S * x + mOf(x) - 1]
            if (a < l1) l1 = a; if (a > h1) h1 = a; if (b < l2) l2 = b; if (b > h2) h2 = b
        }
        if (h1 < 0) { l1 = 0; l2 = 0 }
        nfLo = l1; nfSpan = h1 - l1 + 1; nlLo = l2; nlSpan = h2 - l2 + 1
        nfOff = IntArray(nfSpan + 1); nlOff = IntArray(nlSpan + 1)
        for (x in from until N) { nfOff[P[S * x] - l1 + 1]++; nlOff[P[S * x + mOf(x) - 1] - l2 + 1]++ }
        for (x in 0 until nfSpan) nfOff[x + 1] += nfOff[x]
        for (x in 0 until nlSpan) nlOff[x + 1] += nlOff[x]
        nfAdj = IntArray(nfOff[nfSpan]); nlAdj = IntArray(nlOff[nlSpan])
        val f1 = nfOff.copyOf(nfSpan)
        val f2 = nlOff.copyOf(nlSpan)
        for (x in from until N) {
            val ev = x * 2 + (T[x].toInt() shr 6)
            nfAdj[f1[P[S * x] - l1]++] = ev
            nlAdj[f2[P[S * x + mOf(x) - 1] - l2]++] = ev
        }
        val byUse = IntComparator { a, b ->
            val ua = used[a shr 1]
            val ub = used[b shr 1]
            if (ub != ua) ub.compareTo(ua) else (a shr 1).compareTo(b shr 1)
        }
        for (x in 0 until nfSpan) if (nfOff[x + 1] - nfOff[x] > 1) stableSort(nfAdj, nfOff[x], nfOff[x + 1], byUse)
        for (x in 0 until nlSpan) if (nlOff[x + 1] - nlOff[x] > 1) stableSort(nlAdj, nlOff[x], nlOff[x + 1], byUse)
    }

    /** Целые по первой части, по второй части и длине (точный поиск узла по частям). */
    private fun exactIndex() {
        firstAdj = IntArray(nfAdj.size) { nfAdj[it] shr 1 }
        val byRest = IntComparator { a, b ->
            val d = P[S * a + 1].compareTo(P[S * b + 1])
            if (d != 0) d else lenOf(a).compareTo(lenOf(b))
        }
        for (x in 0 until nfSpan) if (nfOff[x + 1] - nfOff[x] > 1) stableSort(firstAdj, nfOff[x], nfOff[x + 1], byRest)
    }

    /** Узел куска длины ln из частей q[0 … m) — двоичным поиском; −1 — нет. */
    private fun find(q: IntArray, m: Int, ln: Int): Int {
        val f = q[0] - nfLo
        if (q[0] < 0 || f < 0 || f >= nfSpan || m < 2 || m > S) return -1
        var lo = nfOff[f]
        var hi = nfOff[f + 1]
        while (lo < hi) { val mid = (lo + hi) ushr 1; if (P[S * firstAdj[mid] + 1] < q[1]) lo = mid + 1 else hi = mid }
        for (e in lo until nfOff[f + 1]) {
            val x = firstAdj[e]
            if (P[S * x + 1] != q[1]) break
            if (lenOf(x) == ln && mOf(x) == m) {
                var same = true
                for (j in 2 until m) if (P[S * x + j] != q[j]) { same = false; break }
                if (same) return x
            }
        }
        return -1
    }

    private fun tierOfLen(ln: Int): Int {
        var u = -1
        var x = 0
        while (x < L && sizeL[x] < ln) { u = x; x++ }
        return u + 1
    }

    // ---------------------------------------------------------------- поиск
    /**
     * Поиск без таблицы: ctx — номера символов куска текста (−1 — символ не из обучения), offset — его место в тексте,
     * sides — по сторонам места окон [начало, конец) снизу вверх. Классы окон L куска — как при обучении.
     */
    fun query(ctx: IntArray, offset: Int, sides: List<List<IntArray>>): ChunksAnswer {
        val m = ctx.size
        val letters = IntArray(m)
        for (q in 0 until m) { val c = ctx[q]; letters[q] = if (c >= 0 && c < A && used[c] >= k) c else -1 }
        val rows = ArrayList<IntArray>()
        rows.add(letters)
        val sims = ArrayList<FloatArray>()
        val buf = IntArray(4096)
        val scan = Scan()
        var checksTotal = 0
        for (t in 0..maxTier) {
            val ln = sizeL[t]
            val row = IntArray(m) { -1 }
            val sim = FloatArray(m)
            rows.add(row); sims.add(sim)
            for (q in ln - 1 until m) {
                val c = partsOf(rows, t, q - ln + 1, q + 1, buf)
                val id = if (c >= 0) find(buf, c, ln) else -1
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
                val id = if (c >= 0) find(buf, c, ln) else -1
                if (id >= 0) return@map WindowAnswer(id, 1.0, true, 1)
                scan.nearest(t, s, e, ln, rows, ctx)
                checksTotal += scan.nearChecks
                WindowAnswer(scan.nearId, scan.nearSim, false, scan.nearChecks)
            }
        }
        // Для рисунка: найденные узлы и их части (один шаг вниз).
        val shown = LinkedHashMap<Int, Map<String, Any?>>()
        val lettersMemo = HashMap<Int, IntArray>()
        fun lettersOf(x: Int): IntArray {
            if (x < A) return intArrayOf(x)
            lettersMemo[x]?.let { return it }
            val set = LinkedHashSet<Int>()
            for (j in 0 until mOf(x)) for (c in lettersOf(P[S * x + j])) set.add(c)
            val v = set.toIntArray()
            v.sort()
            lettersMemo[x] = v
            return v
        }
        fun info(x: Int): Map<String, Any?> = linkedMapOf(
            "id" to x, "used" to used[x], "kept" to true, "level" to max(0, tierOf(x)),
            "sides" to (if (x < A) 2 else if (T[x] < 64) 5 else 2),
            "letters" to lettersOf(x), "parts" to (if (x < A) IntArray(0) else P.copyOfRange(S * x, S * x + mOf(x))),
            "chunk" to textOf(x, 80), "length" to lenOf(x),
        )
        for (list in results) for (r in list) if (r.id >= 0 && (r.exact || r.cos >= TAU) && !shown.containsKey(r.id)) shown[r.id] = info(r.id)
        for (x in ArrayList(shown.values)) for (p in x["parts"] as IntArray) if (!shown.containsKey(p)) shown[p] = info(p)
        return ChunksAnswer(results, ArrayList(shown.values), checksTotal)
    }

    /** Кусок узла по буквам (первые limit): часть j начинается в min(j · длина части, длина − длина части). */
    private fun textOf(x: Int, limit: Int): List<Int?> {
        val size = min(limit, lenOf(x))
        val out = arrayOfNulls<Int>(size)
        fun fill(y: Int, base: Int) {
            if (base >= limit) return
            if (y < A) { if (base < size) out[base] = y; return }
            val sz = CS[T[y].toInt() and 63]
            val ly = lenOf(y)
            for (j in 0 until mOf(y)) fill(P[S * y + j], base + min(j * sz, ly - sz))
        }
        fill(x, 0)
        return out.asList()
    }

    /** Числа памяти после обучения (как сообщение built). */
    fun stats(): Map<String, Any?> {
        var links = 0L
        var partLetters = 0L
        var nodes = 0
        var letterNodes = 0
        for (x in 0 until N) {
            if (x < A) { if (used[x] >= k) letterNodes++; continue }
            nodes++; links += mOf(x); if ((T[x].toInt() and 63) == 0) partLetters += mOf(x)
        }
        return linkedMapOf(
            "k" to k, "merge" to merge, "nodes" to nodes, "letterNodes" to letterNodes, "candidates" to candidatesTotal,
            "forgotten" to candidatesTotal - nodes, "links" to links, "partLetters" to partLetters,
            "reach" to reach, "maxTier" to maxTier, "perTier" to perTier.map { it.json() },
        )
    }

    /** Массивы памяти в прежнем виде (как сообщение dump): длина, слой, части — пулом со смещениями. */
    fun dump(withClasses: Boolean = true): Map<String, Any?> {
        val len = IntArray(N)
        val tier = IntArray(N)
        val pOff = IntArray(N)
        val pCnt = IntArray(N)
        var tot = 0
        for (x in 0 until N) {
            len[x] = lenOf(x); tier[x] = tierOf(x)
            if (x >= A) { val m = mOf(x); pOff[x] = tot; pCnt[x] = m; tot += m }
        }
        val pool = IntArray(tot)
        for (x in A until N) for (j in 0 until pCnt[x]) pool[pOff[x] + j] = P[S * x + j]
        return linkedMapOf(
            "N" to N, "A" to A, "k" to k, "len" to len, "used" to used, "tier" to tier, "pOff" to pOff, "pCnt" to pCnt,
            "pool" to pool, "reach" to reach, "maxTier" to maxTier, "classes" to (if (withClasses) keptRows else null),
        )
    }

    /** Байт на узел после обучения (used, слой, части) — для замера памяти. */
    fun bytes(): Long = used.size * 4L + T.size + P.size * 4L + (nfOff.size + nfAdj.size + nlOff.size + nlAdj.size + firstAdj.size) * 4L

    /** Память после обучения как есть — для сжатия без потерь ([CompactChunks.of]). */
    internal class Raw(
        val A: Int, val k: Int, val tau: Double, val near: Int, val L: Int, val wL: IntArray, val sizeL: IntArray, val CS: IntArray,
        val LENC: IntArray, val O1: IntArray, val M: IntArray, val MC: IntArray, val S: Int, val fast: Boolean, val reach: Int, val maxTier: Int,
        val N: Int, val used: IntArray, val T: ByteArray, val P: IntArray,
    )

    internal fun raw(): Raw = Raw(A, k, TAU, NEAR, L, wL, sizeL, CS, LENC, O1, M, MC, S, fast, reach, maxTier, N, used, T, P)

    /** Сжатая память без потерь: те же ответы, узлы перенумерованы ([CompactChunks]). */
    fun compact(keepUsed: Boolean = true): CompactChunks = CompactChunks.of(raw(), keepUsed)
}
