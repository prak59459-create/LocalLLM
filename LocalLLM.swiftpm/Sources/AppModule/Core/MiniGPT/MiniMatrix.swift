import Foundation
#if canImport(Accelerate)
import Accelerate

/// 行列の掛け算を vDSP_mmul（行優先・連続した行列の C = A · B）で計算する。
///
/// 古い CBLAS（cblas_sgemm・cblas_sgemv・cblas_scopy）は iOS 16.4 から非推奨で、Swift Playgrounds に警告がたくさん出る。
/// 新しい CBLAS はコンパイラへの -DACCELERATE_NEW_LAPACK の指定が要り、Swift Playgrounds では指定できないので、vDSP を使う。
/// 並びが違う（転置）・行の間が空いている行列は、連続した形に写してから掛ける。
/// C = A·B と Cᵀ = Bᵀ·Aᵀ のうち、写す量が少ないほうで計算する（大きな重みの行列を写さずに済むほう）
enum MiniMatrix {
    typealias In = UnsafePointer<Float>
    typealias Out = UnsafeMutablePointer<Float>

    /// 置いてある行列（rows × columns、行の間隔 stride）
    private struct Stored {
        var pointer: In
        var rows: Int
        var columns: Int
        var stride: Int

        var isContiguous: Bool { stride == columns || rows == 1 }
        var count: Int { rows * columns }

        /// 置いてある形のまま（transposed なら転置して）連続した形で読むのに、写す数
        func copyCost(transposed: Bool) -> Int {
            if transposed { return isContiguous ? count : 2 * count }
            return isContiguous ? 0 : count
        }
    }

    /// C = alpha · op(A) · op(B) + beta · C（op(A) は m × k、op(B) は k × n、C は m × n。どれも行優先で、lda・ldb・ldc は行の間隔）
    static func gemm(transA: Bool, transB: Bool, m: Int, n: Int, k: Int, alpha: Float, a: In, lda: Int, b: In, ldb: Int,
                     beta: Float, c: Out, ldc: Int) {
        guard m > 0, n > 0 else { return }
        guard k > 0, alpha != 0 else {
            scaleRows(c, rows: m, columns: n, stride: ldc, by: beta)
            return
        }
        let storedA = Stored(pointer: a, rows: transA ? k : m, columns: transA ? m : k, stride: lda)
        let storedB = Stored(pointer: b, rows: transB ? n : k, columns: transB ? k : n, stride: ldb)
        let writesDirectly = alpha == 1 && beta == 0 && (ldc == n || m == 1)
        // C = op(A)·op(B)
        let directCost = storedA.copyCost(transposed: transA) + storedB.copyCost(transposed: transB) + (writesDirectly ? 0 : m * n)
        // Cᵀ = op(B)ᵀ·op(A)ᵀ（最後に Cᵀ を転置する）
        let swappedCost = storedB.copyCost(transposed: !transB) + storedA.copyCost(transposed: !transA) + m * n
        var temporaries: [Out] = []
        defer { for pointer in temporaries { pointer.deallocate() } }
        func temporary(_ count: Int) -> Out {
            let pointer = Out.allocate(capacity: max(count, 1))
            temporaries.append(pointer)
            return pointer
        }
        let product: Out
        if directCost <= swappedCost {
            let left = contiguous(storedA, transposed: transA, temporary: temporary)
            let right = contiguous(storedB, transposed: transB, temporary: temporary)
            product = writesDirectly ? c : temporary(m * n)
            vDSP_mmul(left, 1, right, 1, product, 1, vDSP_Length(m), vDSP_Length(n), vDSP_Length(k))
        } else {
            let left = contiguous(storedB, transposed: !transB, temporary: temporary)
            let right = contiguous(storedA, transposed: !transA, temporary: temporary)
            let swapped = temporary(n * m)
            vDSP_mmul(left, 1, right, 1, swapped, 1, vDSP_Length(n), vDSP_Length(m), vDSP_Length(k))
            product = writesDirectly ? c : temporary(m * n)
            // swapped（n × m）を転置して m × n に
            vDSP_mtrans(swapped, 1, product, 1, vDSP_Length(m), vDSP_Length(n))
        }
        if !writesDirectly { combine(product, into: c, rows: m, columns: n, stride: ldc, alpha: alpha, beta: beta) }
    }

    /// 置いてある行列を、連続した形で読めるようにする（transposed なら転置した形。写さずに済めば元のまま）
    private static func contiguous(_ stored: Stored, transposed: Bool, temporary: (Int) -> Out) -> In {
        var source = stored.pointer
        if !stored.isContiguous {
            let packed = temporary(stored.count)
            vDSP_mmov(stored.pointer, packed, vDSP_Length(stored.columns), vDSP_Length(stored.rows),
                      vDSP_Length(stored.stride), vDSP_Length(stored.columns))
            source = In(packed)
        }
        guard transposed else { return source }
        let flipped = temporary(stored.count)
        // rows × columns を columns × rows に
        vDSP_mtrans(source, 1, flipped, 1, vDSP_Length(stored.columns), vDSP_Length(stored.rows))
        return In(flipped)
    }

    /// C[i] = alpha · P[i] + beta · C[i]（行ごと。C の行の間隔は stride）
    private static func combine(_ product: In, into c: Out, rows: Int, columns: Int, stride: Int, alpha: Float, beta: Float) {
        var a = alpha, b = beta
        let length = vDSP_Length(columns)
        for row in 0..<rows {
            let target = c + row * stride, source = product + row * columns
            if beta == 0 {
                vDSP_vsmul(source, 1, &a, target, 1, length)
            } else {
                if beta != 1 { vDSP_vsmul(target, 1, &b, target, 1, length) }
                vDSP_vsma(source, 1, &a, target, 1, target, 1, length)
            }
        }
    }

    /// C の各行を beta 倍する（0 なら 0 にする）
    private static func scaleRows(_ c: Out, rows: Int, columns: Int, stride: Int, by beta: Float) {
        guard beta != 1 else { return }
        var b = beta
        for row in 0..<rows {
            if beta == 0 {
                vDSP_vclr(c + row * stride, 1, vDSP_Length(columns))
            } else {
                vDSP_vsmul(c + row * stride, 1, &b, c + row * stride, 1, vDSP_Length(columns))
            }
        }
    }

    /// y = A · x（A は rows × columns、行優先・連続）
    static func gemv(_ a: In, rows: Int, columns: Int, x: In, into y: Out) {
        guard rows > 0, columns > 0 else { return }
        vDSP_mmul(a, 1, x, 1, y, 1, vDSP_Length(rows), 1, vDSP_Length(columns))
    }

    /// y[i × yStride] = x[i × xStride]（count 個。cblas_scopy の代わり）
    static func copy(_ x: In, stride xStride: Int, into y: Out, stride yStride: Int, count: Int) {
        guard count > 0 else { return }
        vDSP_mmov(x, y, 1, vDSP_Length(count), vDSP_Length(xStride), vDSP_Length(yStride))
    }
}
#endif
