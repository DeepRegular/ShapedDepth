# ShapedDepth for AviSynth+

高 bit の映像を階調をなるべく保ったまま低い bit 数へ落とす `ShapedDepth` と、焼き付いたバンディングをならす `ShapedDeband` の、AviSynth+ プラグインです。

ソニーの SBMV（Super Bit Mapping for Video）について公開されている特許をもとに、独自に作りました。ソニーの製品ではなく、同社の承認や提携もありません。出力がソニーの処理と一致する保証もありません。

64bit 版の AviSynth+ で使います。[Releases](https://github.com/DeepRegular/ShapedDepth/releases) の zip を展開し、`x64/ShapedDepth.dll` を `plugins64+` に入れてください。

[English](#english)

## ShapedDepth

高 bit の映像を、少ない bit 数へ落とします。丸め誤差は、目につきにくい細かいノイズに変わります。

```
ShapedDepth(clip, int bits=8, int filter=1, float noise=0.25, bool chroma=true, bool temporal=false, int seed=0, bool full)
```

| 引数 | 内容 |
|---|---|
| `bits` | 出力の bit 数。8 / 10 / 12 / 14 / 16 |
| `filter` | 1〜3 は特許に載っている係数。ノイズの強さは 2 < 1 < 3。0 は単純な丸め |
| `noise` | 同じ値が続く場所に足す微小ノイズの振幅（出力 1 段が 1.0）。模様が固定するのを防ぐ |
| `chroma` | false なら色差は単純な丸めにする |
| `temporal` | true なら微小ノイズをフレームごとに変える |
| `seed` | 微小ノイズの種 |
| `full` | フルレンジとして変換するか。省略時はフレームプロパティ `_ColorRange`、無ければ RGB はフル、YUV はリミテッド |

入力の bit 数が出力以下なら、値を変えずに bit 数だけ合わせます。

## ShapedDeband

すでに映像に焼き付いているバンディングを見つけてならし、ShapedDepth で `bits` に落とします。8bit の映像を 10bit や 16bit で出すときはこちらを使います。

```
ShapedDeband(clip, ...（ShapedDepth と同じ引数）, int radius=32, float thr=1.0, float density=0.5, int band=8, bool show=false)
```

| 引数 | 内容 |
|---|---|
| `radius` | ならす範囲の最大半径（輝度の画素数）。帯の幅が広いときは 64 などに上げる |
| `thr` | 元の値から動かしてよい量（`band` の 1 段が 1.0）。これを超えると弱まり、2 倍で元のまま |
| `density` | 段差がこの割合より密な場所は、絵柄とみなして弱める |
| `band` | バンディングができたときの bit 数。10bit の映像でも、8bit で作られたものなら 8 のまま |
| `show` | 効いている場所を白で表示する |

1 段分の差しかない淡い絵柄や、±1 段の弱い粒状ノイズは、バンディングと区別できないので一緒にならされます。

## 例

```
ShapedDepth(8)                      # 10bit などの高 bit の映像を 8bit へ
ShapedDeband(10)               # 8bit の映像のバンディングをならして 10bit へ
ShapedDeband(16, radius=64)    # 後段の処理に 16bit で渡す
```

## 対応形式

プレーナー形式（Y、YUV、YUVA、RGB、RGBA）の 8〜16bit。32bit float は 16bit に直してから処理します。YUY2 や RGB24/32/48/64 は先にプレーナーへ変換してください。マルチスレッドは `MT_NICE_FILTER` です。

CPU に合わせて SSE4.1・AVX・AVX2 の処理を自動で選びます。どれを使っても出力は同じです。

## もとにした資料

- 特開2009-081848（SBMV に関する特許）: `ShapedDepth` に使用。誤差帰還の 12 タップ係数（図15〜17）と、固定値の検出
- 米国特許 8,665,315（特開2011-040910）: `ShapedDeband` に使用。偽輪郭の検出と、可変タップの低域フィルター

特許に数値や式の無いところ（半径の決め方、2 回目の平滑化、しきい値の既定値、微小ノイズの振幅、段差と絵柄の見分け方の一部）は独自に決めました。元の値がちょうど出力の段に乗っている平坦部にはノイズを足しません。

## ビルド

Linux で `./build-linux-cross.sh`。clang、lld と、cargo-xwin が展開した MSVC SDK が要ります。

出力先は `bin/x64/ShapedDepth.dll` です。

## 動作確認

Wine 上の AviSynth+ 3.7.6 で確認しました。実機の Windows では未確認です。

## ライセンス

GNU General Public License バージョン 2、またはそれ以降（`COPYING.txt`）。`include/avisynth` は AviSynth+ のヘッダーで、各ファイルの先頭に書かれた条件に従います。

# English

An AviSynth+ plugin (64-bit only) with two filters:

- `ShapedDepth` reduces bit depth and turns the rounding error into fine noise that is hard to see.
- `ShapedDeband` finds banding already baked into the picture, smooths it, and reduces the result to `bits` with `ShapedDepth`. Use it to output 8-bit video at 10 or 16 bits.

It is an independent implementation based on published patents about Sony's SBMV (Super Bit Mapping for Video). It is not a Sony product, is not endorsed by or affiliated with Sony, and is not guaranteed to match the output of Sony's processing.

Unpack the zip from [Releases](https://github.com/DeepRegular/ShapedDepth/releases) and copy `x64/ShapedDepth.dll` to `plugins64+`.

```
ShapedDepth(clip, int bits=8, int filter=1, float noise=0.25, bool chroma=true, bool temporal=false, int seed=0, bool full)
ShapedDeband(clip, ...(same as ShapedDepth), int radius=32, float thr=1.0, float density=0.5, int band=8, bool show=false)
```

| Argument | Meaning |
|---|---|
| `bits` | Output bit depth: 8, 10, 12, 14 or 16 |
| `filter` | 1 to 3 pick the coefficients given in the patent; noise strength is 2 < 1 < 3. 0 is plain rounding |
| `noise` | Amplitude of the small noise added where the value is constant (1.0 is one output level) |
| `chroma` | false rounds the chroma planes plainly |
| `temporal` | true changes the small noise on every frame |
| `seed` | Seed of the small noise |
| `full` | Treat as full range. By default taken from `_ColorRange`; without it RGB is full and YUV is limited |
| `radius` | Largest smoothing radius in luma pixels. Raise it for wide bands |
| `thr` | How far a value may move (1.0 is one level of `band`). The effect fades above this and is gone at twice the value |
| `density` | Areas where steps are denser than this are taken for picture detail and smoothed less |
| `band` | Bit depth at which the banding was made |
| `show` | Show where the filter acts, in white |

Faint detail only one level high, and weak grain of one level, cannot be told from banding and are smoothed with it.

Input is planar Y, YUV(A) or RGB(A) at 8 to 16 bits; 32-bit float is converted to 16 bits first. The filters are `MT_NICE_FILTER` and pick SSE4.1, AVX or AVX2 code to suit the CPU. The output is the same with all of them.

Tested with AviSynth+ 3.7.6 under Wine, not yet on a real Windows machine.

License: GNU GPL version 2 or later (`COPYING.txt`). The AviSynth+ headers in `include/avisynth` carry their own terms.
