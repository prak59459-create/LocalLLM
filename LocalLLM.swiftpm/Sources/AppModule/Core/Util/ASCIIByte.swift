import Foundation

/// よく使う ASCII の文字のバイト。
///
/// Swift Playgrounds は、エディタで開いているファイルをプレビュー用にコンパイルし直すとき、関数の中の文字列リテラルを
/// `__designTimeString(_:fallback:)`（文字列の型しか返さない）の呼び出しに置き換える。そのため関数の中で
/// `UInt8(ascii: "{")`・`scalar == "%"`・`let c: Character = "a"` のように文字列リテラルを 1 文字として使うと、
/// そのファイルを開いたときにエラーになる（Xcode の普通のビルドでは出ない）。関数の中では次のように書く:
/// - バイト: `ASCIIByte.leftBrace`（ここの定数。数で書いてあるので置き換えられない）
/// - Unicode.Scalar: `"%".scalar`
/// - Character: `Character("a")`
/// CI（Tools/ci/check_preview_literals.py）が、この書き方になっているかを確かめる
enum ASCIIByte {
    static let quote: UInt8 = 0x22          // "
    static let comma: UInt8 = 0x2C          // ,
    static let minus: UInt8 = 0x2D          // -
    static let slash: UInt8 = 0x2F          // /
    static let digit0: UInt8 = 0x30         // 0
    static let colon: UInt8 = 0x3A          // :
    static let lessThan: UInt8 = 0x3C       // <
    static let greaterThan: UInt8 = 0x3E    // >
    static let leftBracket: UInt8 = 0x5B    // [
    static let backslash: UInt8 = 0x5C      // \
    static let rightBracket: UInt8 = 0x5D   // ]
    static let lowerB: UInt8 = 0x62         // b
    static let lowerF: UInt8 = 0x66         // f
    static let lowerN: UInt8 = 0x6E         // n
    static let lowerR: UInt8 = 0x72         // r
    static let lowerT: UInt8 = 0x74         // t
    static let lowerU: UInt8 = 0x75         // u
    static let lowerX: UInt8 = 0x78         // x
    static let leftBrace: UInt8 = 0x7B      // {
    static let rightBrace: UInt8 = 0x7D     // }
}

extension String {
    /// 1 文字の文字列の、その文字（Unicode.Scalar）。関数の中で Unicode.Scalar のリテラルの代わりに使う（ASCIIByte を参照）
    var scalar: Unicode.Scalar { unicodeScalars.first! }
}
