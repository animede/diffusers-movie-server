"""バックエンド定義(宣言的カタログ)。

各バックエンドの起動方法・ポート・ヘルス/busy 判定・env プリセットを1か所に集約する。
プリセットの env セットは backends/minimax-h3/README.md「VRAM級別クイックスタート」
「VRAM対応表と主な環境変数(早見表)」、および backends/ltx2_5/app/config.py の
実測構成(docs/phase0-*.md)に基づく。

注意:
- H3_TE_DEVICE=cuda:1 を含む README の起動例は GPU:1 を使うため、プリセットからは
  既定で外してある(必要なら overrides={"H3_TE_DEVICE": "cuda:1"} で明示指定する)。
- overrides はホワイトリスト方式(下記 override_allowed())。任意 env 注入は拒否する。
"""

from __future__ import annotations

import re
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Preset:
    name: str
    env: dict[str, str]
    description: str
    vram_hint: str  # 想定VRAM(実測ベースの目安)
    # 推奨 step 数と LoRA(2026-12-09、docs/h3-preset-guide-20261209.md §5)。N step = モデル評価 N-1 回。
    # /api/v1/backends で返し、各アプリが既定値の根拠として参照する。None は「プリセットとして推奨無し」。
    steps_default: int | None = None
    lora_default: str = ""


@dataclass(frozen=True)
class BackendDef:
    name: str
    dir: Path                 # run.sh のあるディレクトリ
    run_script: str           # 起動コマンド(dir 相対)
    port: int
    health_path: str          # ヘルスチェック用 GET パス
    health_timeout_s: float   # 起動→ヘルスOKまでの待ちタイムアウト
    presets: dict[str, Preset]
    default_preset: str
    description: str = ""
    toggles: dict[str, dict[str, str]] = field(default_factory=dict)  # 例: turbo
    # coresident 起動時に要求する「可視 GPU の空き VRAM の最小値」(MiB)。None なら
    # procman.CORESIDENT_MIN_FREE_MB(動画バックエンド向けの 40GB)。
    coresident_min_free_mb: int | None = None

    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


# ---------------------------------------------------------------------------
# minimax-h3 (port 8631)
# ---------------------------------------------------------------------------

H3_PRESETS = {
    "96gb": Preset(
        name="96gb",
        env={},
        description="既定(env なし)。全モデル常駐、起動時プリロードで常駐 87.3GB。96GB 専有前提。"
                    "**ref2va 主体の用途では 96gb-int8 の方が 1.8倍速い(168.4s → 92.7s)**: "
                    "bf16 では transformer_ref(66GB)と TE-nf4(21GB)が同時に載らず、"
                    "リクエストごとに transformer_ref の再ロード(実測 34.7秒)が入るため。",
        vram_hint="常駐 87.3GB / t2va peak ~92GB",
    ),
    "96gb-int8": Preset(
        name="96gb-int8",
        # 2026-08-24 実測(RTX PRO 6000 96GB、768×448・8秒・turbo・seed 777・ref2va、
        # 定常状態 = transformer_ref ロード済みの2本目):
        #   96gb (bf16) : 合計 168.4s / denoise 20.5s / decode 5.4s / 固定費 142.6s / peak 87.9GB
        #   96gb-int8   : 合計  92.7s / denoise 20.9s / decode 5.5s / 固定費  66.3s / peak 73.8GB
        # denoise/decode はほぼ同じで、差は丸ごと固定費(142.6s → 66.3s)。bf16 は
        # transformer_ref(66GB)+ TE-nf4(21GB)が 96GB に同時に載らず、リクエストごとに
        # transformer_ref を 34.7秒かけて載せ替えていた。int8(34GB)なら
        # 34 + 21 + VAE 11 = 66GB で全部常駐でき、この載せ替えが消える。
        # 残る 66.3s の内訳: 参照エンコード ~55s(README も ref2va のボトルネックと記載)
        # + VAE の GPU⇔CPU 往復 11.6s(TE_QUANT=bnb-4bit のときだけ発生する設計)。
        # turbo は load 時トグル・リクエスト単位のどちらでも指定できる
        # (2026-08-24 に _validate_combination() の無条件拒否を comfy 形式限定へ修正した。
        #  既定の lightx2v 版は diffusers ネイティブで int8 と併用できる)。
        #
        # **int8 の代償(ref2va 以外の用途では要検討)**:
        #  - denoise 単体は bf16 の方が 5〜14% 速い(README: t2i 2.07s vs 2.40s /
        #    t2va 14.05s vs 14.81s)。ref2va で int8 が勝つのは載せ替えが消えるからで、
        #    載せ替えが元々起きない用途では逆転しうる。
        #  - **同一 seed でも bf16 とは出力が変わる**(README: PSNR 19dB の軌道分岐)。
        #    bf16 とのビット再現が要る対照実験では 96gb を使うこと。
        env={"H3_TRANSFORMER_QUANT": "int8"},
        description="96GB機の ref2va 最適(transformer int8)。96gb(bf16)比 1.8倍速の "
                    "合計 92.7s(denoise 20.9s / decode 5.5s / 固定費 66.3s)。"
                    "int8(34GB)なら transformer_ref と TE-nf4 が同時常駐でき、bf16 で "
                    "毎リクエスト発生していた transformer_ref の載せ替え(34.7s)が消える。"
                    "代償: denoise 単体は bf16 が 5〜14% 速く、同一 seed でも bf16 とは "
                    "出力が変わる(PSNR 19dB の軌道分岐)。ref2va 主体でないなら 96gb を。",
        vram_hint="ref2va peak 73.8GB(768×448・8秒。96gb bf16 は 87.9GB)",
    ),
    "48gb-lowvram": Preset(
        name="48gb-lowvram",
        # README「48GB級(推奨: 高速化フル)」から H3_TE_DEVICE=cuda:1 を除いたもの
        # (GPU:1 は使わない方針。必要なら overrides で明示)。
        # 注意: H3_KEEP_TRANSFORMER=1 は runner.py のガードにより
        # (H3_TE_DEVICE または H3_TE_PROJ)+ H3_VIDEO_VAE_FP16=1 が必須のため、
        # TE_DEVICE を外したこのプリセットには含められない(Phase 1 実機で確認)。
        # 高速化フルにしたい場合は overrides で H3_TE_DEVICE=cuda:1(または
        # H3_TE_PROJ)+ H3_KEEP_TRANSFORMER=1 を明示すること。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
        },
        description="48GB級のフェーズ循環 + TE prune + fp16 デコード。README 推奨構成から "
                    "H3_TE_DEVICE=cuda:1 と(それが前提条件の)H3_KEEP_TRANSFORMER=1 を除外"
                    "(overrides で追加可)。",
        vram_hint="t2va peak ~38.9GB",
    ),
    "48gb-hyperflow": Preset(
        name="48gb-hyperflow",
        # HyperFlow 8step LoRA(videorebirth/hyperflow、ref2va 対応の flow-map 蒸留)。
        # 2026-09-26 実測(RTX PRO 5000 Blackwell 48GB、768×448・5秒・ref2va・seed 12345):
        #   HyperFlow 8step : 合計 160〜173s / denoise 94〜111s / peak 42.6GB
        #   lightx2v 8step  : 合計 117.7s   / denoise 61.6s     / peak 41.1GB(同条件)
        #   lightx2v 4step  : 合計  98.6s   / denoise 52.4s     / peak 40.8GB(同条件)
        # 1step あたりの時間は3構成ともほぼ同じ(8.2〜9.2s)。品質はユーザー目視 A/B で
        # 「lightx2v 8step(バランス)よりわずかに上」(1seed 判定)。コスト +40〜50% の
        # 品質 tier として opt-in 選択する用途向け。既定 tier は現行 lightx2v のまま。
        # 注意: H3_HYPERFLOW=1 はプロセス単位で turbo(lightx2v)と排他
        # (runner が両方指定を起動時に拒否)。turbo トグルとの併用不可。
        # steps は 8 固定(σグリッドが重みに焼き込み、runner が強制する)。
        # ライセンス: MiniMax H3 Community License(EU/UK/韓国/米国は要許諾。日本は制限外)。
        env={
            "H3_HYPERFLOW": "1",
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "int8",
        },
        description="HyperFlow 8step LoRA(ref2va 品質 tier、48GB 級で成立)。lightx2v 8step より"
                    "品質わずかに上・コスト +40〜50%。turbo トグルと排他、steps 8 固定。",
        vram_hint="ref2va peak 42.6GB(768×448・5秒)",
    ),
    "96gb-pruned-resident": Preset(
        name="96gb-pruned-resident",
        # ref2va を AdaLN-pruned int8wo(H3_PRUNED)+ 全常駐(H3_KEEP_REF2VA)で回す最速構成。
        # 実測根拠: docs/h3-pruned-lowvram-20261001.md 行4
        # (RTX PRO 6000 96GB、ref2va 768×448・5s・4step・turbo・seed 12345、定常 = 同一プロセスの
        #  2回目以降):
        #   現行 int8(非 pruned)         : 合計 41.8〜51.9s / peak 41.1GB
        #   この構成(transformer_ref・TE・VAE 全常駐): 合計 24.2s / peak 52.2GB
        #   (denoise 開始時の常駐 45.8GB、transformer_ref 22.2GB)
        # 出力は pruned 系内でビット一致(配置換えのみ)。非 pruned int8 とは量子化レシピが違うため
        # 別値(目視・PSNR で同等品質)。
        # 注意:
        #  - 96GB 級(空き 60GB 以上)専用。48GB/32GB には載らない(peak 52.2GB)→ 48gb-pruned-lowvram。
        #  - H3_PRUNED は ref2va 専用。t2va 側は従来どおり(LOWVRAM=1 の載せ替え経路)。
        #  - H3_PRUNED は H3_TRANSFORMER_QUANT=int8 必須、H3_HYPERFLOW / H3_LOWVRAM=group と排他
        #    (runner が起動時に RuntimeError)。HyperFlow tier(48gb-hyperflow)とは別プリセット。
        #  - turbo(lightx2v)トグル併用・steps 4 の実測。トグルは別途 {"turbo": true} で指定する。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "int8",
            "H3_PRUNED": "1",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "1",
        },
        description="96GB機の ref2va 最速(AdaLN-pruned int8wo + transformer_ref/TE/VAE 全常駐)。"
                    "定常 24.2s(現行 int8 の 41.8〜51.9s)。peak 52.2GB のため 96GB 級専用。"
                    "HyperFlow と排他。",
        vram_hint="ref2va peak 52.2GB / 定常 total 24.2s(768×448・5秒・turbo 4step)",
    ),
    "48gb-pruned-lowvram": Preset(
        name="48gb-pruned-lowvram",
        # ref2va を pruned + 全常駐 + 低VRAM手法4種で 29GB 台に収める構成(48GB/32GB 級向け)。
        # 実測根拠: docs/h3-pruned-lowvram-20261001.md 行7
        # (96GB カード上でバラスト確保により空き VRAM を制限して模擬。実 48/32GB カードは未確認):
        #   現行 int8(非 pruned): 合計 41.8〜51.9s / peak 41.1GB / 成立する空き ≈40GiB+
        #   この構成            : 合計 27.3〜27.6s / peak 29.06GB / 成立する空き 29GiB(3/3 成功)
        #   (denoise 開始時の常駐 23.3GB。denoise 14.0〜14.3s、1step 4.67s)
        # 追加フラグの役割(いずれも配置換えのみで出力はビット一致):
        #   H3_TE_DIET        -2.9GiB(未使用 lm_head の解放 + embed_tokens の CPU ブリッジ化)
        #   H3_VAE_SPLIT      -6GB(窓ピーク。encode/decode 窓に必要な側だけ GPU へ)
        #   H3_REF_PREFIX_PARK -0.84GiB(prefix KV を継続 forward 以外は pinned CPU へ。
        #                     H3_REF_PREFIX_CACHE_SINGLE=1 が前提 → run.sh 既定だが明示しておく)
        #   H3_TE_STREAM      -13GiB(TE の LM 層を pinned host に置き窓付きで GPU へ流す。encode +0.2〜0.4s)
        # 注意:
        #  - **ホスト RAM に pinned 約 15GiB を使う**(TE の LM 層)。空き RAM が
        #    H3_TE_STREAM_MIN_FREE_RAM_GB(既定 10)未満だと適用がガードされる。
        #  - 32GB 級は TTS/LLM 等の同居 GPU 利用が無い前提(空き 29GiB が成立下限)。
        #  - H3_PRUNED は ref2va 専用。H3_TRANSFORMER_QUANT=int8 必須、
        #    H3_HYPERFLOW / H3_LOWVRAM=group と排他。HyperFlow tier(48gb-hyperflow)とは併用不可。
        #  - turbo(lightx2v)トグル併用・steps 4 の実測。トグルは別途 {"turbo": true} で指定する。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "int8",
            "H3_PRUNED": "1",
            "H3_KEEP_REF2VA": "1",
            "H3_TE_DIET": "1",
            "H3_VAE_SPLIT": "1",
            "H3_REF_PREFIX_CACHE_SINGLE": "1",
            "H3_REF_PREFIX_PARK": "1",
            "H3_TE_STREAM": "1",
            # VAE 退避の pinned CPU マスター方式(commit ae0bfe7)。この構成は VAE 非常駐で
            # 毎リクエスト GPU<->CPU 往復(実測 3.9s)があり、pinned 化で 25.5s -> 24.0s
            # (-1.4s、出力フレーム完全一致、2026-10-07 GPU1 実カード A/B)。代償は
            # pinned ホスト RAM +5.4GiB(docs/h3-single-gpu-32gb-20261007.md §4)。
            "H3_VAE_PINNED": "1",
        },
        description="48GB/32GB 級の ref2va 低VRAMフル(pruned + 全常駐 + TE_DIET/VAE_SPLIT/"
                    "PREFIX_PARK/TE_STREAM)。peak 29.06GB・定常 27.5s(現行 int8 は 41.1GB・"
                    "41.8〜51.9s)。ホスト RAM に pinned 約15GiB を使う。HyperFlow と排他。"
                    "実カード未確認(バラスト模擬)。",
        vram_hint="ref2va peak 29.06GB / 成立する空き 29GiB / ホストRAM pinned ~15GiB",
    ),
    "dual-realtime-ref2va": Preset(
        name="dual-realtime-ref2va",
        # ref2va の連続生成をリアルタイム化する 2GPU 構成(GPU0=denoise、GPU1=decode)。
        # **gpus="0,1" 必須**(H3_DECODE_DEVICE=cuda:1 が2枚目の可視GPUを指す)。
        # 実測根拠(2026-10-05、RTX PRO 6000 + RTX PRO 5000、commits 579b761/9c67d90):
        #   384×704・7.29s クリップ(175f)・turbo(lightx2v)4step・短辺1024・連続9本:
        #     352×640 … cadence 6.47s(実時間の 0.89 倍)/ denoise 5.4〜5.6s / GPU1 decode 4.0s
        #     (ハーネス実測 scratchpad runs3/lx352.json。GPU0 peak 49.8GB / GPU1 5.7GB)
        #   解像度・短辺はリクエスト側で指定する(プリセットは常駐・経路のみを決める)。
        # 構成要素:
        #   H3_PRUNED_QUANT=int8dyn-convrot + H3_PRUNED_COMPILE=3 … ConvRot int8 を
        #     ブロック単位 torch.compile(初回リクエストに +10〜13s のコンパイルが乗る)
        #   H3_REF_LATENT_CACHE … 同一参照画像の VAE エンコードをスキップ(bit 一致)
        #   H3_DECODE_STREAM + H3_DECODE_DEVICE=cuda:1 … denoise 完了でロックを手放し
        #     decode を GPU1 で次リクエストと並行(latent はホスト経由 4〜5MB/本)
        #   H3_DECODE_VAE=light … LynnReal light VAE(decode 1.3倍速、同一 latent 比較
        #     PSNR 40dB/SSIM 0.991。ライセンスは minimax-h3-community = H3 本体と同じ)
        # 注意:
        #  - PDMD 2-NFE LoRA(さらに高速)は品質(質感荒れ)でユーザー判断により不採用。
        #    turbo トグル(lightx2v 4step)で使うこと。
        #  - GPU1 decode の出力は GPU0 decode と bit 一致しない(PSNR 37.6dB、目視同等)。
        #  - 単機 96GB+48GB での実測。HyperFlow / H3_LOWVRAM=group と排他。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "int8",
            "H3_PRUNED": "1",
            # ck-w4a8(comfy-kitchen W4A8)へ切替(2026-10-07、A/B 済み):
            # int8dyn-convrot+compile3 比で denoise 13.0->9.4s(-28%)・常駐 21.6->14.9GB・
            # peak 28.9->20.5GB・目視品質同等(docs/h3-comfy-kitchen-w4a8-20261007.md)。
            # kitchen カーネルは compile 不要(H3_PRUNED_COMPILE は convrot 系限定の
            # 既存ガードで自動無効のため指定しない)。リップシンクの実会話確認は
            # ユーザー目視待ち — 問題があれば int8dyn-convrot + COMPILE=3 へ戻す。
            "H3_PRUNED_QUANT": "ck-w4a8",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "1",
            "H3_REF_LATENT_CACHE": "1",
            "H3_DECODE_STREAM": "1",
            "H3_DECODE_DEVICE": "cuda:1",
            "H3_DECODE_VAE": "light",
            # 待機(fl2va)用の turbo を fl2v 専用 4step にする(shift 6 自動切替込み)。
            # これが無いと run.sh 既定の ref2v 8step が base にも転用され、待機だけ
            # ソフトな絵になる(2026-10-07 実測: ラプラシアン分散 58->100 で発話と同水準に)。
            "H3_TURBO_LORA_FILE_BASE": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
            # 待機(fl2va)の入口は「VAE 退避(pageable 2.3s)→ base ロード 4.2s」で、
            # ここに会話ターンが衝突すると中断が効くまで最大 ~6.5s 待つ(2026-10-07 実測)。
            # pinned 化で退避が 0.24s になり窓が縮む。ref2va 定常(VAE 常駐)には影響なし、
            # 出力フレーム完全一致。pinned ホスト RAM +5.4GiB(commit ae0bfe7)。
            # 注: base も ck-w4a8 pruned + H3_BASE_PINNED にする選択肢あり(-32gb 版で
            # 採用済み、base ロード 4.2s -> restore 2.0s)。この 96GB 版は待機品質の
            # 確実性を優先して int8 フル base を維持(ユーザー判断で切替可)。
            "H3_VAE_PINNED": "1",
            # ref(ck-w4a8 pruned)の pinned 退避。96GB では通常 KEEP_REF2VA 両常駐
            # (coexist)が成立して free 自体が呼ばれないが、空きVRAMが閾値(42.7GB)を
            # 割った窓では従来 ck 再ロード 9.5s に落ちていた — その退避を park 0.06s /
            # restore 2.0s に置換する保険。ホスト RAM +13.6GiB pinned(2026-10-08)。
            "H3_REF_PINNED": "1",
            # 同じく coexist 不成立窓の保険: fl2va の encode 後 TE 解放をスキップし、
            # 次の会話ターンの TE 再ロード(~15s)と ref-prefix 再エンコードを防ぐ。
            # coexist 成立時は元々 TE を残すため挙動不変。
            "H3_FL2VA_KEEP_TE": "1",
        },
        description="ref2va 連続生成のリアルタイム構成(2GPU: denoise + decode 分離、"
                    "pruned int8 compile + latent キャッシュ + light VAE)。352×640・7.3秒"
                    "クリップで cadence 6.47s(実時間の 0.89 倍)。gpus=\"0,1\" 必須。"
                    "HyperFlow と排他。",
        vram_hint="GPU0 peak 49.8GB(96GB級必須・48GBには不可 → -32gb 版へ)/ GPU1 ~6GB(8GB級可)/ cadence 6.47s(352×640・7.3s クリップ)",
    ),
    "dual-realtime-ref2va-32gb": Preset(
        name="dual-realtime-ref2va-32gb",
        # dual-realtime-ref2va の低VRAM版(GPU0 = 32GB 級(RTX 5090)/ 48GB 級向け)。
        # **gpus="0,1" 必須**。GPU1 は 8GB 級で可(使用 5.6〜5.8GB を窓 7.9GiB で実測)。
        # 実測根拠(2026-10-05 probe、GPU0 をバラストで制限、352×640・7.29s クリップ・
        # turbo 4step・連続9本):
        #   GPU0 窓 46GiB(48GB級) … cadence 6.97s / peak(alloc)27.3GB
        #   GPU0 窓 30.6GiB(5090級)… cadence 7.03s / peak 27.3GB
        #   成立下限 = GPU0 の空き約 27.5GiB(26.5GiB は denoise 活性 OOM)
        #   出力は dual-realtime-ref2va とビット一致(低VRAM 4種は配置換えのみ)。
        # **推奨解像度は 352×640**(リクエスト側で指定)。2026-10-05 の高さ比較では
        #   608(6.91s、余裕+5.5%)を揺らぎ吸収のため推奨していたが、2026-10-07 の
        #   重ね投入 cadence 再計測(scripts/ref2va_cadence_probe.py、GPU0 空き30GiB +
        #   GPU1 空き7.9GiB)で 352×608=6.34s / 352×640=6.77s(0.93x)/ 384×640=7.40s
        #   (1.015x、境界)と 640 でも十分な余裕が確認できたため 640 へ引き上げた
        #   (docs/h3-single-gpu-32gb-20261007.md §3)。保守的に行くなら 608。
        #   384×640 以上は計算律速でリアルタイム境界〜超過(VRAM は 384×704 でも
        #   peak 27.7GB で問題にならない)。
        # 追加コスト: cadence +0.3〜0.6s(park 0.3s + TE_STREAM encode +0.2〜0.4s)、
        # ホスト RAM に pinned 約13GiB + VAE CPU 常駐 約4.5GiB(RSS ~28GiB)。
        # 注意:
        #  - 32GB 級は GPU0 の空き 28GiB 以上が必要 = **動画エンジン専有が前提**
        #    (TTS/LLM は CPU か別ホストへ。ltx25 nvfp4-32gb と同じ条件)。
        #  - H3_VAE_SPLIT はこの構成で必須(無しだと 32GB 級は denoise OOM)。decode が
        #    GPU1 に居るため decoder 4.5GiB が GPU0 に一切載らなくなる。
        #  - H3_REF_PREFIX_PARK と decode 重ねの衝突は commit 547f7e1 で修正済み。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            # base(t2va/fl2va 待機)も ck-w4a8 pruned 化(2026-10-08)。Kijai の
            # fl2va_pruned_w4a8_mixed を scripts/convert_kijai_w4a8.py で変換した
            # キャッシュ(models/prequant/transformer_base_pruned_ck_w4a8)を使う。
            # int8 フル base(33GB)は 32GB 窓に載らず待機生成が不可だったが、ck base
            # (12.5GB)で初めて 32GB 単騎でも待機が成立する: 実測(GPU1、320×448)
            # fl 窓 peak 15.97GB / 352×640 で 16.75GB、ref 窓 peak 20.31GB。品質は
            # 同一 seed で int8 フル base と mean diff 8.9/255(4step の揺らぎ水準)・
            # シャープさ同等。fl2v turbo(lightx2v)は attn/ff の 312 層のみで AdaLN
            # 因子を持たないため pruned でもそのまま適用できる。
            "H3_TRANSFORMER_QUANT": "ck-w4a8",
            # base の都度ロード(ck キャッシュ 8.5s)を pinned CPU マスター退避に置換:
            # park 0.27s(ポインタ付替えのみ)/ restore 2.0s(13GiB pinned H2D)。
            # 初回のみマスター構築 9.6s。ホスト RAM +13GiB pinned(2026-10-08 実測)。
            "H3_BASE_PINNED": "1",
            # ref 側も同じ pinned 退避(この低VRRAM構成では decode 窓・fl2va 入口の
            # _free_transformer_ref() により**連続会話ターンでも毎回 ck 再ロード 9.5s を
            # 払っていた**)。park 0.06s / restore 2.0s。ホスト RAM +13.6GiB pinned。
            "H3_REF_PINNED": "1",
            # fl2va(待機)の encode 後 TE 解放をスキップ(ck base 13GB なら TE
            # ~4GB と同居できる)。TE 再ロード 8s + DIET/STREAM 再適用 7s +
            # ref-prefix 再エンコード 3s が会話ターンから消える。
            # 3点セットの実測(2026-10-08、バラスト制限 speech⇄idle サイクル):
            #   32GB 窓(空き30GiB): speech 定常 41.7->15.8s / idle 15.5->13.8s、
            #     peak speech 23.31GB / idle 21.08GB(余裕 6.7GB)
            #   24GB 窓(空き23GiB、KEEP_REF2VA_VAE=0): speech 43.6->17.5s /
            #     idle 13.7s、peak 20.31GB(余裕 2.7GB)
            # 代償: ホスト RAM pinned 合計 ~45GiB(TE_STREAM 13 + base 13 + ref 13.6 +
            # VAE 5.4)。RAM 64GB 機では REF_PINNED か TE_STREAM のどちらかを削ること
            # (131GB 機の実測で avail 14GB まで低下、スワップ増加なし)。
            "H3_FL2VA_KEEP_TE": "1",
            "H3_PRUNED": "1",
            # ck-w4a8(comfy-kitchen W4A8)へ切替(2026-10-07、A/B 済み):
            # int8dyn-convrot+compile3 比で denoise 13.0->9.4s(-28%)・常駐 21.6->14.9GB・
            # peak 28.9->20.5GB・目視品質同等(docs/h3-comfy-kitchen-w4a8-20261007.md)。
            # kitchen カーネルは compile 不要(H3_PRUNED_COMPILE は convrot 系限定の
            # 既存ガードで自動無効のため指定しない)。リップシンクの実会話確認は
            # ユーザー目視待ち — 問題があれば int8dyn-convrot + COMPILE=3 へ戻す。
            "H3_PRUNED_QUANT": "ck-w4a8",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "1",
            "H3_REF_LATENT_CACHE": "1",
            "H3_DECODE_STREAM": "1",
            "H3_DECODE_DEVICE": "cuda:1",
            "H3_DECODE_VAE": "light",
            # 待機(fl2va)用の turbo を fl2v 専用 4step にする(shift 6 自動切替込み)。
            # これが無いと run.sh 既定の ref2v 8step が base にも転用され、待機だけ
            # ソフトな絵になる(2026-10-07 実測: ラプラシアン分散 58->100 で発話と同水準に)。
            "H3_TURBO_LORA_FILE_BASE": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
            # 待機(fl2va)の入口は「VAE 退避(pageable 2.3s)→ base ロード 4.2s」で、
            # ここに会話ターンが衝突すると中断が効くまで最大 ~6.5s 待つ(2026-10-07 実測)。
            # pinned 化で退避が 0.24s になり窓が縮む。ref2va 定常(VAE 常駐)には影響なし、
            # 出力フレーム完全一致。pinned ホスト RAM +5.4GiB(commit ae0bfe7)。
            "H3_VAE_PINNED": "1",
            "H3_TE_DIET": "1",
            "H3_VAE_SPLIT": "1",
            "H3_REF_PREFIX_CACHE_SINGLE": "1",
            "H3_REF_PREFIX_PARK": "1",
            "H3_TE_STREAM": "1",
        },
        description="ref2va リアルタイムの低VRAM版(GPU0 32GB/48GB 級 + GPU1 8GB 級)。"
                    "推奨 352×640・7.3秒クリップで cadence 6.77s、GPU0 peak 27.3GB(空き 28GiB "
                    "以上必要)。2026-10-08: base も ck-w4a8 pruned 化 + base/ref pinned 退避 + "
                    "fl2va TE 保持で、32GB 単騎の speech⇄idle サイクルが成立"
                    "(320×448 で speech 定常 15.8s / idle 13.8s、peak 23.3GB)。ホスト RAM "
                    "~55GiB 使用(pinned 計 ~45GiB)。gpus=\"0,1\" 必須。HyperFlow と排他。",
        vram_hint="GPU0 peak 27.3GB(空き28GiB以上・32GB級可)/ GPU1 ~6GB(8GB級可)/ "
                  "cadence 6.77s(推奨 352×640・7.3s クリップ)/ ホストRAM ~55GiB(pinned 計 ~45GiB)",
    ),
    "ref2va-only-32gb": Preset(
        name="ref2va-only-32gb",
        # ref2va 単独モード(fl2va 待機を使わない)の単機 32GB 級版(2026-10-08)。
        # 待機は**無音 ref2va**(audio 無し・mute=true・待機用プロンプト)で代替する。
        # base transformer が一切ロードされないため:
        #   - base⇄ref のスワップが構造的に消滅(衝突窓の問題クラスごと不要)
        #   - ホスト RAM: base pinned 13GiB 不要(pinned 計 ~32GiB)
        #   - ディスク: base の ck キャッシュ 12GB 不要
        # 実測(GPU1 をバラストで空き 30GiB に制限、320×448、seed 701-705):
        #   speech(音声 3.46s/90f)定常 13.7s / 無音待機 5s(124f)15.4s /
        #   speech⇄待機のプロンプト切替時 +2.7s(single prefix cache の再エンコード)/
        #   peak 25.6GB(切替時の prefix MISS エンコード窓。余裕 4.6GB)
        # 単機(DECODE_DEVICE 無し・decode ローカル)。VAE は常駐(KEEP_REF2VA_VAE=1)。
        # 注意: 無音 ref2va の待機クリップは fl2va と違い first=last の完全ループに
        # ならない(クリップ切替で絵がジャンプしうる。クライアント側でクロスフェード等
        # の緩和を推奨)。TRANSFORMER_QUANT/BASE_PINNED は「万一 fl2va を呼ばれても
        # 32GB で破綻しない」ための保険(通常は base 未ロードのまま)。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "ck-w4a8",
            "H3_BASE_PINNED": "1",
            "H3_PRUNED": "1",
            "H3_PRUNED_QUANT": "ck-w4a8",
            "H3_REF_PINNED": "1",
            "H3_FL2VA_KEEP_TE": "1",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "1",
            "H3_REF_LATENT_CACHE": "1",
            "H3_DECODE_STREAM": "1",
            "H3_DECODE_VAE": "light",
            "H3_VAE_PINNED": "1",
            "H3_TE_DIET": "1",
            "H3_VAE_SPLIT": "1",
            "H3_REF_PREFIX_CACHE_SINGLE": "1",
            "H3_REF_PREFIX_PARK": "1",
            "H3_TE_STREAM": "1",
        },
        description="ref2va 単独モードの単機 32GB 級版(待機は無音 ref2va で代替、"
                    "fl2va/base 不使用 = スワップ消滅)。320×448 で speech 定常 13.7s / "
                    "無音待機 15.4s、peak 25.6GB(空き 28GiB 以上)。単機 1GPU で完結。"
                    "ホスト RAM ~42GiB(pinned 計 ~32GiB)。",
        vram_hint="peak 25.6GB(空き28GiB以上・32GB級可)/ 単機 1GPU / speech 13.7s・"
                  "待機 15.4s(320×448)/ ホストRAM ~42GiB(pinned 計 ~32GiB)",
    ),
    # 2026-12-06: RTX PRO 5000 48GB 単機のリアルタイム構成(GPU1 不使用)。ref2va-only-32gb を土台に、
    #   NVFP4 transformer(QKV のみ W4A8)+ ブロック compile + LoRA 融合 + 埋め込みキャッシュ + Sol-H3-VAE 高速エンジン
    #   (GPU 上 uint8、潜在 52 固定長詰め、起動時プリウォーム)。r-n-v 実測(development-notes 15.19):
    #   352×640・7.29s クリップ・3 steps で cadence 7.20s(0.99 倍)、320×576 相当で 5.85s。peak ~40GB。
    #   H3_SOL_PREWARM はプロファイル h3-portrait-352x640(定常 52x40x22、先頭 320×576 = 52x36x20)向け。
    #   steps は r-n-v の UI で 3 にする(4 だと denoise +1.3s)。待機は silent_ref2va(base 不使用)が前提。
    "realtime-ref2va-sol-48gb": Preset(
        name="realtime-ref2va-sol-48gb",
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "ck-w4a8",
            "H3_BASE_PINNED": "1",
            "H3_PRUNED": "1",
            "H3_PRUNED_QUANT": "ck-nvfp4",
            "H3_NVFP4_KEEP_W4A8_LAYERS": "attn.to_q,attn.to_k,attn.to_v",
            "H3_BLOCK_COMPILE": "1",
            "H3_LORA_FUSE": "2",
            "H3_PROMPT_EMBEDS_CACHE": "1",
            "H3_REF_PINNED": "1",
            "H3_FL2VA_KEEP_TE": "1",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "1",
            "H3_REF_LATENT_CACHE": "1",
            "H3_DECODE_STREAM": "1",
            "H3_DECODE_VAE": "sol",
            "H3_SOL_ENGINE": "fast",
            "H3_SOL_UINT8": "1",
            "H3_SOL_PAD_T": "52",
            "H3_SOL_MAX_ENGINES": "2",
            "H3_SOL_PREWARM": "52x40x22,52x36x20",
            "H3_VAE_PINNED": "1",
            "H3_TE_DIET": "1",
            "H3_VAE_SPLIT": "1",
            "H3_REF_PREFIX_CACHE_SINGLE": "1",
            "H3_REF_PREFIX_PARK": "1",
            "H3_TE_STREAM": "1",
        },
        description="RTX PRO 5000 48GB 単機リアルタイム(2026-12-06): NVFP4(QKV は W4A8)+ compile + LoRA 融合 + "
                    "埋め込みキャッシュ + Sol-H3-VAE 高速エンジン。352×640・3 steps で cadence 7.20s(0.99 倍)。"
                    "gpus=\"0\"、待機は silent_ref2va、steps 3 推奨。",
        vram_hint="peak ~40GB(48GB 級単機)/ 352×640 cadence 7.2s・320×576 相当 5.9s(3 steps)/ ホスト RAM ~42GiB",
    ),
    "realtime-ref2va-lx4-48gb": Preset(
        name="realtime-ref2va-lx4-48gb",
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "ck-w4a8",
            # 2026-12-06: ホスト RAM 94GB 機で OOM(backend 共有メモリ 66.9GB)。待機専用モデルの pinned 退避をやめる
            # (待機 1 本ごとに ck キャッシュから再ロード ~8.5s、会話の速さには影響しない)。
            "H3_BASE_PINNED": "0",
            "H3_PRUNED": "1",
            "H3_PRUNED_QUANT": "ck-nvfp4",
            "H3_NVFP4_KEEP_W4A8_LAYERS": "attn.to_q,attn.to_k,attn.to_v",
            "H3_BLOCK_COMPILE": "1",
            "H3_LORA_FUSE": "2",
            "H3_PROMPT_EMBEDS_CACHE": "1",
            "H3_REF_PINNED": "1",
            "H3_FL2VA_KEEP_TE": "1",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "1",
            "H3_REF_LATENT_CACHE": "1",
            "H3_DECODE_STREAM": "1",
            "H3_DECODE_VAE": "sol",
            "H3_SOL_ENGINE": "fast",
            "H3_SOL_UINT8": "1",
            "H3_SOL_PAD_T": "52",
            "H3_SOL_MAX_ENGINES": "2",
            "H3_SOL_PREWARM": "52x40x22,52x36x20",
            "H3_SOL_REF_OFFLOAD": "1",  # prewarm 後に Sol fp32 本体を CPU へ(-6.5GB、速度・出力は不変。2026-12-06)
            "H3_VAE_PINNED": "0",  # 同上(-5.4GiB)
            "H3_TE_DIET": "1",
            "H3_VAE_SPLIT": "1",
            "H3_REF_PREFIX_CACHE_SINGLE": "1",
            "H3_REF_PREFIX_PARK": "1",
            "H3_TE_STREAM": "1",
            # 2026-12-06 画質対策(development-notes 15.20): 発話は 4 step 用に蒸留された ref2v LoRA を強度 0.8
            # (metadata の scale 0.0625 x 0.8)で使う。r-n-v は steps=3(= 評価 2 回)で投げる。8 step 用を
            # 2 回評価で回すより顔のちらつきが 16 → 13 に下がり、止まりかけも減る。顔へ寄る傾向は r-n-v 側の
            # 参照余白(H3_REFERENCE_MARGIN=0.85)と「参照の背景・服装を保つ」プロンプトで打ち消す。
            "H3_TURBO_LORA_FILE": "minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
            "H3_TURBO_LORA_SCALE": "0.05",
            # 待機(fl2va = base)は fl2v 専用 4 step LoRA(shift 6 自動切替)。これが無いと上の ref2v 用が base にも
            # 転用される。
            "H3_TURBO_LORA_FILE_BASE": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
            # 拡大表示でのブロックノイズ対策(GPU 時間は不変)。
            "H3_VIDEO_CRF": "16",
            # 2026-12-07: mp4 書き出し 0.47s(medium)が最初の応答に乗るので速い preset に(15.42)。
            "H3_VIDEO_X264_PRESET": "veryfast",
        },
        description="realtime-ref2va-sol-48gb + 4 step 用 ref2v LoRA(強度 0.8)・fl2v 待機 LoRA・CRF 16(2026-12-06 画質対策): NVFP4(QKV は W4A8)+ compile + LoRA 融合 + "
                    "埋め込みキャッシュ + Sol-H3-VAE 高速エンジン。352×640・3 steps で cadence 7.20s(0.99 倍)。"
                    "gpus=\"0\"、待機は silent_ref2va、steps 3 推奨。",
        vram_hint="peak ~40GB(48GB 級単機)/ 352×640 cadence 7.2s・320×576 相当 5.9s(3 steps)/ ホスト RAM ~42GiB",
    ),
    "ref2va-only-24gb": Preset(
        name="ref2va-only-24gb",
        # ref2va 単独モードの単機 24GB 級(4090 等)版(2026-10-08)。-32gb 版との差分は
        # KEEP_REF2VA_VAE=0(VAE をフェーズごとに pinned 退避)のみ。
        # 実測(GPU1 をバラストで空き 23GiB に制限、320×448、seed 601-607):
        #   speech 定常 15.4〜15.8s / 無音待機 5s 17.4s / プロンプト切替時 +2.6s /
        #   peak 20.42GB(余裕 2.6GB)。OOM なし(speech 2連→無音3連→speech 2連の混在)。
        # **VAE=1(常駐)は 24GB 窓では不可**: speech⇄待機のプロンプト切替で
        # single prefix cache が MISS になり、TE の前置きエンコード活性が
        # 余裕 1.6GB に収まらず OOM する(実機で再現)。VAE=0 が正解。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_TRANSFORMER_QUANT": "ck-w4a8",
            "H3_BASE_PINNED": "1",
            "H3_PRUNED": "1",
            "H3_PRUNED_QUANT": "ck-w4a8",
            "H3_REF_PINNED": "1",
            "H3_FL2VA_KEEP_TE": "1",
            "H3_KEEP_REF2VA": "1",
            "H3_KEEP_REF2VA_VAE": "0",
            "H3_REF_LATENT_CACHE": "1",
            "H3_DECODE_STREAM": "1",
            "H3_DECODE_VAE": "light",
            "H3_VAE_PINNED": "1",
            "H3_TE_DIET": "1",
            "H3_VAE_SPLIT": "1",
            "H3_REF_PREFIX_CACHE_SINGLE": "1",
            "H3_REF_PREFIX_PARK": "1",
            "H3_TE_STREAM": "1",
        },
        description="ref2va 単独モードの単機 24GB 級版(4090 等。待機は無音 ref2va、"
                    "VAE はフェーズごと pinned 退避)。320×448 で speech 定常 15.4s / "
                    "無音待機 17.4s、peak 20.4GB(空き 23GiB 以上)。単機 1GPU で完結。",
        vram_hint="peak 20.4GB(空き23GiB以上・24GB級可)/ 単機 1GPU / speech 15.4s・"
                  "待機 17.4s(320×448)/ ホストRAM ~42GiB(pinned 計 ~32GiB)",
    ),
    "48gb-dual": Preset(
        name="48gb-dual",
        # README「48GB級(推奨: 高速化フル)」そのまま(2GPU分担)。
        # GPU0 = transformer/denoise、GPU1 = text_encoder(H3_TE_DEVICE=cuda:1)。
        env={
            "H3_LOWVRAM": "1",
            "H3_TE_PRUNE": "1",
            "H3_TE_DEVICE": "cuda:1",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_KEEP_TRANSFORMER": "1",
        },
        description="2GPU分担(GPU0=transformer、GPU1=text_encoder)+ transformer常駐。"
                    "README 48GB級推奨構成。過去実測 t2i ~10s / t2va ~44s。"
                    "注意: 参照系(ref2va)は TE 側 GPU に約24GB 必要(24GBカードは境界)。",
        vram_hint="GPU0 ~35GB + GPU1 ~数GB〜20GB(TE)",
    ),
    "32gb-group": Preset(
        name="32gb-group",
        env={"H3_LOWVRAM": "group", "H3_TE_PRUNE": "1"},
        description="32GB級以下の block offload(H3_LOWVRAM=group)+ TE prune。",
        vram_hint="t2va peak ~28.7GB(prune 併用で ~17.7GB)",
    ),
    "16gb-proj": Preset(
        name="16gb-proj",
        env={
            "H3_LOWVRAM": "group",
            "H3_TE_PROJ": "NicoLab28/ClipProj-MiniMax-H3",
            "H3_VIDEO_VAE_FP16": "1",
            "H3_ATTN_BACKEND": "default",
        },
        description="16GB 単体向け(投影TE + fp16 デコード + SDPA)。README の 16GB 起動例どおり "
                    "H3_ATTN_BACKEND=default を含む(sm_120 で sage を使うなら overrides で上書き)。",
        vram_hint="peak ~11.4GB",
    ),
}

# 2026-12-07: RTX 5090(32GB)向け。lx4-48gb から Sol 実行体を 1 形(352×640 の固定長 52)に絞る(-4.4GB、
# r-n-v 側は H3_STARTUP_LOWRES=0 で最初のチャンクも 352×640)。待機は silent_ref2va(固定付き)前提で base
# transformer を使わない(fl2va 待機を使うと base の入れ替えでピーク 41GB 台になる)。development-notes 15.38。
H3_PRESETS["realtime-ref2va-lx4-32gb"] = Preset(
    name="realtime-ref2va-lx4-32gb",
    env={**H3_PRESETS["realtime-ref2va-lx4-48gb"].env,
         "H3_SOL_MAX_ENGINES": "1",
         "H3_SOL_PREWARM": "52x40x22"},
    description="realtime-ref2va-lx4-48gb の 32GB 版: Sol 実行体を 352×640・固定長 52 の 1 形に絞る。"
                "r-n-v は H3_STARTUP_LOWRES=0(最初のチャンクも 352×640)、待機は silent_ref2va(H3_IDLE_PIN=1)。",
    vram_hint="ref2va 単独で peak ~29GB 見込み(5090 32GB)。fl2va 待機は使わないこと",
)

# 2026-12-07: 24GB 級向け(development-notes 15.48)。Sol は参照エンジンにし、本体(attention/FF を bf16、3.25GB)を
# ピン留めして デコードの間だけ GPU へ転送、その間 transformer_ref は pinned へ退避。上限 22GB の模擬でピーク 18.7〜18.9GB、
# GPU 全体 22.3GiB、PRO 6000 で 7.29s クリップの連続生成 0.85 倍(decode と次の denoise の重ね合わせは止まる)。
H3_PRESETS["realtime-ref2va-lx4-24gb"] = Preset(
    name="realtime-ref2va-lx4-24gb",
    env={**H3_PRESETS["realtime-ref2va-lx4-32gb"].env,
         "H3_SOL_ENGINE": "ref",
         "H3_SOL_PREWARM": "",
         "H3_SOL_PAD_T": "0",
         "H3_SOL_REF_OFFLOAD": "1",
         "H3_SOL_REF_BF16": "1",
         "H3_SOL_DECODE_PARK": "1"},
    description="realtime-ref2va-lx4-32gb の 24GB 級版: Sol 参照エンジン(本体 bf16 をピン留めして都度転送)+ デコード中は "
                "transformer を退避。r-n-v は H3_STARTUP_LOWRES=0、待機は silent_ref2va(H3_IDLE_PIN=1)。",
    vram_hint="ref2va 単独で peak ~19GB(GPU 全体 ~22.3GiB)。PRO 6000 で cadence 0.85 倍(352×640)",
)

# 推奨 step 数と LoRA を H3 の全プリセットに付ける(2026-12-09 の実測、docs/h3-preset-guide-20261209.md §5)。
# 既定は run.sh と同じ「ref2v 8step v1.0 を 4 step(評価 3 回)」。学習どおりの 9 step は 2 倍のコストで線がわずかに締まる程度。
_H3_STEPS_LORA_DEFAULT = (4, "lightx2v ref2v 8step v1.0(turbo 時。評価 3 回。run.sh 既定)")
_H3_STEPS_LORA = {
    "96gb": (30, "なし(bf16 同一が要る対照実験用。turbo トグルで 8step v1.0・4 step)"),
    "48gb-hyperflow": (8, "HyperFlow 8step(steps 8 固定、turbo と排他)"),
    "realtime-ref2va-sol-48gb": (3, "なし(評価 2 回)"),
    "realtime-ref2va-lx4-48gb": (3, "lightx2v ref2v 4step v1.0 ×0.8(評価 2 回。4step LoRA は 16:9 で参照の外側に背景を作ることがある)"),
    "realtime-ref2va-lx4-32gb": (3, "同 lx4-48gb"),
    "realtime-ref2va-lx4-24gb": (3, "同 lx4-48gb"),
}
for _name in list(H3_PRESETS):
    _steps, _lora = _H3_STEPS_LORA.get(_name, _H3_STEPS_LORA_DEFAULT)
    H3_PRESETS[_name] = dataclasses.replace(H3_PRESETS[_name], steps_default=_steps, lora_default=_lora)

H3 = BackendDef(
    name="h3",
    dir=REPO_ROOT / "backends" / "minimax-h3",
    run_script="run.sh",
    port=8631,
    health_path="/api/status",
    health_timeout_s=600.0,  # 96gb 既定は起動時プリロードで数分かかる
    presets=H3_PRESETS,
    default_preset="96gb",
    description="MiniMax-H3 動画+音声生成(同期API、/api/status ポーリング)",
    toggles={"turbo": {"H3_TURBO_LORA": "1"}},
)

# ---------------------------------------------------------------------------
# ltx2_5 (port 8632)
# ---------------------------------------------------------------------------

LTX25_PRESETS = {
    "nf4": Preset(
        name="nf4",
        env={},
        description="既定(bnb 4bit transformer、遅延ロード)。",
        vram_hint="peak ~17.2GB",
    ),
    "fp8": Preset(
        name="fp8",
        # ⚠ OFFLOAD_MODE=none との併用は 48GB では不可(2026-08-22 実測、2回検証)。
        # ltx25 単体で 42〜45GB まで伸び、**512×288・3秒という最小構成でも OOM** する。
        # 同居プロセスのキャッシュを解放して余白を 2.4GB 増やしても再現したので、
        # 「他プロセスに圧迫されていたから」ではなく fp8 全常駐そのものが 48GB 級に
        # 対して大きすぎる。vram_hint の「常駐 ~18GB」は model オフロード時の値。
        # 速度が要るなら nf4-fast(全常駐でも ~28GB)を使う。
        env={"LTX25_TRANSFORMER_PRECISION": "fp8"},
        description="fp8 layerwise casting(bf16 相当品質)。48GB級向け(model オフロード)。",
        vram_hint="常駐 ~18GB / peak ~29GB(オフロードあり。none 併用は48GBで OOM)",
    ),
    "nf4-fast": Preset(
        name="nf4-fast",
        # nf4 は peak ~17.2GB と軽いので、48GB なら全常駐にできる。
        # 既定の model オフロードは毎ステップ transformer が CPU⇄GPU を往復して
        # 大幅に遅くなるため、速度優先ならこちら。
        env={"OFFLOAD_MODE": "none"},
        description="bnb 4bit transformer + オフロードなし。48GB級で速度優先。",
        vram_hint="peak ~17.2GB 相当(全常駐)",
    ),
    "bf16": Preset(
        name="bf16",
        env={"LTX25_TRANSFORMER_PRECISION": "bf16", "OFFLOAD_MODE": "none"},
        description="bf16 リリース重み全常駐(オフロードなし)。96GB級向け。",
        vram_hint="transformer ~38GB + TE/VAE",
    ),
    "nvfp4-fast": Preset(
        name="nvfp4-fast",
        # 公式 NVFP4 蒸留 transformer(Blackwell ネイティブ FP4)。sm_120 専用。
        # FP4 テンサーコア GEMM(torch._scaled_mm)で denoise の Linear が
        # bf16 比 ~1.8倍(活性化量子化コスト込み、GEMM 素は ~3.4倍)。
        # NVENC p4(2026-09-04): このプリセットはリアルタイム用途専用のため
        # mp4 encode も速度側へ倒す(低画素では画質差軽微)。プリセットに
        # 焼き込むことで「クライアントが override を付け忘れると p7 に戻る」
        # 状態を防ぐ(MV が使う nf4-fast 等は従来どおり既定 p7 = 最終出力品質)。
        # CUDA Graph(2026-09-09): transformer.forward 全体を capture/replay して
        # denoise のカーネル起動律速を潰す(app/cudagraph.py、実測 denoise 3.8x・
        # 出力 bit 一致)。OFFLOAD_MODE=none のこのプリセットに焼き込む
        # (他プリセットは従来どおり eager。LoRA ジョブは自動で eager に落ちる)。
        env={"LTX25_TRANSFORMER_PRECISION": "nvfp4", "OFFLOAD_MODE": "none",
             "LTX25_NVENC_PRESET": "p4", "LTX25_CUDA_GRAPH": "1"},
        description="公式 NVFP4 蒸留 transformer + FP4 GEMM 全常駐 + NVENC p4 + CUDA Graph denoise。sm_120(Blackwell)専用・速度最優先。",
        vram_hint="transformer ~19GB + TE/VAE(全常駐)",
    ),
    "nvfp4-32gb": Preset(
        name="nvfp4-32gb",
        # nvfp4-fast の 32GB 級(RTX 5090)向け派生(2026-09-27)。全常駐が
        # ~32.5GB 必要で 32GB カードには載らない(空き31GB制限のバラスト実測で
        # ロード段階 OOM を確認)問題を、リアルタイム用途で不要な常駐の削減で
        # 解決する:
        #   - LTX25_LOAD_UPSAMPLERS=0: latent/temporal upsampler 非ロード(-1.2GB)。
        #     upscale/temporal_upscale/t2i(diffusion 品質経路)は明確なエラーになる。
        #   - LTX25_TE_DIET=1: Gemma TE の embed_tokens(bf16 1.88GB)を CPU へ
        #     ブリッジ+lm_head スキップ(全トークン logits ~0.5GB の一時確保も
        #     消える)。app/tediet.py 参照。
        # 合計 -3.1GB 常駐 + -0.5GB 一時で、全常駐 ~29.4GB → 空き31GB(5090
        # ヘッドレス相当)に収まる想定。速度は nvfp4-fast と同等(削るのは
        # 未使用コンポーネントと埋め込み lookup の配置のみ、denoise 経路は不変)。
        # 48GB 級では nvfp4-fast を使うこと(t2i/upscale も使えるため)。
        # PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True(2026-09-27追加):
        # 実アプリ(realtime-narration)は shape が多く(待機動画/アンカー/ターン先頭
        # 低解像度/本番チャンク)、capture ごとの graph pool 蓄積 + アロケータ断片化で
        # 「reserved but unallocated 1.3〜1.6GB」が発生し、空き31GB制限で境界OOMした
        # (単一shapeの合成テストでは 28.8GB で収まっていた)。expandable_segments は
        # この未使用予約分を回収する。
        # LTX25_TE_STREAM=1(2026-09-27追加): TE の NF4 言語モデル層(~5.0GB)を
        # pinned host に置き、エンコード中だけ窓付き先読みで GPU へ流す
        # (app/testream.py、encode +0.16s・bit一致)。常駐 28.8 -> ~23.8GB。
        # LTX25_CUDA_GRAPH は一度 0 に落とした(会話の多shapeで graph pool が
        # 31GB 予算に収まらず新shapeのworkspace確保がOOM)が、TE_STREAM の
        # 5GB 削減でヘッドルームが戻ったため 1 へ再有効化(会話E2Eで再検証済み)。
        env={"LTX25_TRANSFORMER_PRECISION": "nvfp4", "OFFLOAD_MODE": "none",
             "LTX25_NVENC_PRESET": "p4", "LTX25_CUDA_GRAPH": "1",
             "LTX25_LOAD_UPSAMPLERS": "0", "LTX25_TE_DIET": "1",
             "LTX25_TE_STREAM": "1",
             "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
        description="nvfp4-fast の 32GB 級(RTX 5090)向け派生。upsampler 非ロード + TE ダイエットで"
                    "全常駐を ~29GB に削減、リアルタイム経路(t2av/a2v、upscale なし)専用。",
        vram_hint="全常駐 ~29GB 想定(upscale/t2i 不可)",
    ),
}

# app/config.py の Settings フィールド由来のキーのみ許可(pydantic-settings は
# フィールド名の大文字化を env 名として解決する)。
LTX25_ALLOWED_KEYS = {
    "MODEL_ID", "MODEL_REVISION", "QUANTIZED_MODEL_DIR", "HF_TOKEN",
    "OFFLOAD_MODE", "OUTPUT_DIR", "INPUT_DIR", "LORA_DIR",
    "MAX_UPLOAD_SIZE_MB", "MAX_QUEUE_SIZE", "HISTORY_DB",
    "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL", "LLM_TIMEOUT_SECONDS",
    "LTX25_PORT", "LTX25_TRANSFORMER_PRECISION", "LTX25_NVFP4_CKPT",
    "LTX25_VIDEO_ENCODER", "LTX25_VIDEO_CRF", "LTX25_DECODER",
    "LTX25_LOAD_UPSAMPLERS", "LTX25_TE_DIET", "LTX25_TE_STREAM",
    "LTX25_TE_STREAM_WINDOW", "PYTORCH_CUDA_ALLOC_CONF",
}

LTX25 = BackendDef(
    name="ltx25",
    dir=REPO_ROOT / "backends" / "ltx2_5",
    run_script="run.sh",
    port=8632,
    health_path="/api/health",
    health_timeout_s=60.0,  # 遅延ロードのため起動は軽い
    presets=LTX25_PRESETS,
    default_preset="nf4",
    description="LTX-2.5 動画+音声生成(非同期ジョブ API、POST /api/jobs)",
)

# ---------------------------------------------------------------------------
# minimax-h3-image (port 8633)  — 静止画生成・参照編集(Phase 8、2026-11-11)
# ---------------------------------------------------------------------------

H3IMAGE_PRESETS = {
    "auto": Preset(
        name="auto",
        env={"H3IMG_STEPS": "3"},
        description="VRAM 予算から構成を自動選択(H3IMG_VRAM_GB、既定は GPU 総容量と実際の空きの小さい方)。"
                    "48gb(int8wo)/ 32gb(W4A8)/ 16gb(+TE ストリーミング)/ 8gb(+ブロックストリーミング)。"
                    "生成中の OOM は一段下へ自動で下げて再試行。overrides で H3IMG_VRAM_GB=16 等を指定可。",
        vram_hint="空き VRAM に応じて 4〜38GB",
    ),
    "3step": Preset(
        name="3step",
        env={"H3IMG_STEPS": "3", "H3IMG_TRANSFORMER_QUANT": "int8wo", "H3IMG_TE_STREAM": "0",
             "H3IMG_TRANSFORMER_STREAM": "0"},
        description="既定。pDMD 2-step LoRA マージ済みを 3 step で使う(6 step 比 1.7×、品質ほぼ同等)。"
                    "AdaLN 事前計算テーブル + int8wo、TE は H3 動画の nf4 キャッシュを流用(cuda:1 があればそちら)。",
        vram_hint="GPU0 常駐 ~19GB / peak ~21GB(2048²)+ TE 16〜18GB(別GPU可)",
    ),
    "6step": Preset(
        name="6step",
        env={"H3IMG_STEPS": "6", "H3IMG_TRANSFORMER_QUANT": "int8wo", "H3IMG_TE_STREAM": "0", "H3IMG_TRANSFORMER_STREAM": "0"},
        description="チェックポイント既定の 6 step(LoRA なし)。最高品質、1024² 2.4s / 2048² 7.0s。",
        vram_hint="同上",
    ),
    "2step": Preset(
        name="2step",
        env={"H3IMG_STEPS": "2", "H3IMG_TRANSFORMER_QUANT": "int8wo", "H3IMG_TE_STREAM": "0", "H3IMG_TRANSFORMER_STREAM": "0"},
        description="pDMD 2 step(プレビュー向け)。1024² ~1s だが織り目状の微細パターンが出る。",
        vram_hint="同上",
    ),
    "3step-32gb": Preset(
        name="3step-32gb",
        env={"H3IMG_STEPS": "3", "H3IMG_TRANSFORMER_QUANT": "ck-w4a8", "H3IMG_TE_STREAM": "0"},
        description="W4A8(comfy-kitchen)の 3 step。transformer ~11GB、GEMM は int8wo より速い(2048² 2.8s)。"
                    "TE は常駐(2 枚あれば cuda:1)。1 枚なら 32GB 級向け。",
        vram_hint="GPU0 peak ~13〜14GB + TE 16GB(同居なら peak ~29〜30GB)",
    ),
    "3step-24gb": Preset(
        name="3step-24gb",
        env={"H3IMG_STEPS": "3", "H3IMG_TRANSFORMER_QUANT": "ck-w4a8", "H3IMG_TE_STREAM": "1",
             "H3IMG_TE_DEVICE": "cuda:0"},
        description="W4A8 + TE 層ストリーミング(decoder 51 層を pinned ホストから 1 層ずつ、lm_head 削除・"
                    "埋め込み CPU 化・VAE スワップ、出力 bit 一致)。1 枚 16〜24GB 級向け。"
                    "1024² 1.2s / 2048² 3.4s / 編集 6.0s。ホスト RAM 約 19GB。",
        vram_hint="GPU0 peak 12.5〜13.1GB(2026-11-12 実測、空き 15.5GB に制限して検証。16GB 級でも可)",
    ),
    "3step-8gb": Preset(
        name="3step-8gb",
        env={"H3IMG_STEPS": "3", "H3IMG_TRANSFORMER_QUANT": "ck-w4a8", "H3IMG_TE_STREAM": "1",
             "H3IMG_TRANSFORMER_STREAM": "1", "H3IMG_TE_DEVICE": "cuda:0"},
        description="3step-24gb に加えて transformer 50 ブロックも pinned ホストから先読みしながら流す"
                    "(出力ピクセル一致、速度同等)。1 枚 8〜12GB 級向け。ホスト RAM 約 29GB。",
        vram_hint="GPU0 torch peak 2.4〜2.9GB / プロセス実使用 max 4.2GB(2026-11-12 実測、空き 7.3GB に制限して検証)",
    ),
}

H3IMAGE = BackendDef(
    name="h3image",
    dir=REPO_ROOT / "backends" / "minimax-h3-image",
    run_script="run.sh",
    port=8633,
    health_path="/api/health",
    health_timeout_s=120.0,  # 遅延ロード(初回生成時に ~30s)
    presets=H3IMAGE_PRESETS,
    default_preset="auto",
    description="MiniMax-H3-Image 静止画生成・最大16枚参照の編集(非同期ジョブ API、POST /api/jobs)",
    # 実測: transformer+VAE 常駐 ~19GB・peak ~21GB(GPU0)、TE nf4 ~17GB(cuda:1 があればそちら)。
    coresident_min_free_mb=24576,
)

BACKENDS: dict[str, BackendDef] = {"h3": H3, "ltx25": LTX25, "h3image": H3IMAGE}


# ---------------------------------------------------------------------------
# overrides / 組み合わせバリデーション
# ---------------------------------------------------------------------------

class ValidationError(ValueError):
    """400 に変換されるバリデーションエラー。"""


def override_allowed(backend: str, key: str) -> bool:
    if backend == "h3":
        return key.startswith("H3_")
    if backend == "ltx25":
        return key.startswith("LTX25_") or key in LTX25_ALLOWED_KEYS
    if backend == "h3image":
        return key.startswith("H3IMG_")
    return False


_GPUS_RE = re.compile(r"^[0-9](,[0-9])*$")


def resolve_env(backend_name: str, preset_name: str | None,
                overrides: dict[str, str] | None,
                toggles: dict[str, bool] | None = None,
                gpus: str | None = None) -> tuple[dict[str, str], str]:
    """プリセット + トグル + overrides(+ gpus)を合成した env dict を返す。

    gpus: 実行GPUの選択(例 "0" / "1" / "0,1")。指定時は子プロセスの
    CUDA_VISIBLE_DEVICES に設定される。CUDA は可視GPUを 0 から再番号付けする
    ため、例えば gpus="1" のとき cuda:0 = 物理GPU1 になる点に注意。
    戻り値: (env, 実際に使ったプリセット名)。不正入力は ValidationError。
    """
    backend = BACKENDS.get(backend_name)
    if backend is None:
        raise ValidationError(
            f"未知のバックエンドです: {backend_name!r}(有効: {sorted(BACKENDS)})")

    preset_name = preset_name or backend.default_preset
    preset = backend.presets.get(preset_name)
    if preset is None:
        raise ValidationError(
            f"未知のプリセットです: {preset_name!r}(backend={backend_name}, "
            f"有効: {sorted(backend.presets)})")

    env = dict(preset.env)

    for toggle_name, enabled in (toggles or {}).items():
        if toggle_name not in backend.toggles:
            raise ValidationError(
                f"未知のトグルです: {toggle_name!r}(backend={backend_name}, "
                f"有効: {sorted(backend.toggles)})")
        if enabled:
            env.update(backend.toggles[toggle_name])

    for key, value in (overrides or {}).items():
        if not isinstance(value, str):
            value = str(value)
        if not override_allowed(backend_name, key):
            raise ValidationError(
                f"overrides で許可されていないキーです: {key!r}(backend={backend_name})")
        env[key] = value

    if gpus is not None and gpus != "":
        if not _GPUS_RE.match(gpus):
            raise ValidationError(
                f"gpus の形式が不正です: {gpus!r}(例: \"0\" / \"1\" / \"0,1\")")
        indices = gpus.split(",")
        if len(indices) != len(set(indices)):
            raise ValidationError(f"gpus に重複があります: {gpus!r}")
        env["CUDA_VISIBLE_DEVICES"] = gpus

    _validate_combination(backend_name, env)
    return env, preset_name


# turbo LoRA のうち **comfy 形式(融合QKV、Ostris 版)** だけが int8 と非互換。
# 機序: `apply_turbo_lora()` の `fuse_projections()` が to_q/to_k/to_v を `torch.cat` で
# 融合するが、torchao の Int8Tensor に `aten.cat` カーネルが無い。
# **既定の lightx2v 版(diffusers ネイティブ)は融合しない**ので int8 でも動く。
# バックエンド側の2つのガード(core/runner.py:946、core/settings.py の
# validate_instant_settings)はどちらも `turbo_lora_expected_format() == "comfy"` 条件付き。
# gateway だけが無条件に拒否しており実態と食い違っていた(2026-08-24 修正)。
# 実証: preset=96gb + H3_TRANSFORMER_QUANT=int8 + turbo で 92.7秒の生成に成功
# (transformer_quant="int8" / turbo_lora=true / total_elapsed_s=92.7 をログで確認)。
_H3_TURBO_COMFY_REPOS = ("larryvrh/MiniMax-H3-Turbo-Lora",)
_H3_TURBO_DEFAULT_REPO = "lightx2v/Minimax-h3-Turbo"  # core/runner.py:879 の既定と合わせる


def _h3_turbo_is_comfy_format(env: dict[str, str]) -> bool:
    """この env の turbo LoRA が comfy 形式(融合QKV)か。バックエンドの判定のミラー。"""
    repo = (env.get("H3_TURBO_LORA_REPO") or _H3_TURBO_DEFAULT_REPO).strip()
    return repo in _H3_TURBO_COMFY_REPOS


def _validate_combination(backend_name: str, env: dict[str, str]) -> None:
    if backend_name == "h3":
        turbo = env.get("H3_TURBO_LORA") == "1"
        if turbo and env.get("H3_TRANSFORMER_QUANT") == "int8" and _h3_turbo_is_comfy_format(env):
            raise ValidationError(
                "turbo LoRA(comfy 形式 = 融合QKV)と H3_TRANSFORMER_QUANT=int8 は"
                "併用できません(fuse_projections() の torch.cat が torchao Int8Tensor に"
                "対応していない)。既定の lightx2v 版(diffusers ネイティブ)なら int8 でも"
                f"動きます — H3_TURBO_LORA_REPO を外すか {_H3_TURBO_DEFAULT_REPO!r} にしてください")
        if turbo and env.get("H3_HYPERFLOW") == "1":
            # core/runner.py 側の起動時 RuntimeError を先取りして 400 にする。
            raise ValidationError(
                "H3_HYPERFLOW=1 と turbo(H3_TURBO_LORA=1)は併用できません"
                "(HyperFlow はプロセス単位で lightx2v turbo と排他。"
                "48gb-hyperflow プリセットは turbo トグルなしで使ってください)")
        if env.get("H3_PRUNED") == "1":
            # core/runner.py 側の起動時 RuntimeError を先取りして 400 にする。
            problems = []
            if env.get("H3_TRANSFORMER_QUANT") not in ("int8", "ck-w4a8"):
                # runner 側ガード(core/runner.py ~1122)と同期: ck-w4a8 base
                # (Kijai pruned 変換、2026-10-08)も可。
                problems.append("H3_TRANSFORMER_QUANT=int8 または ck-w4a8 が必要")
            if env.get("H3_HYPERFLOW") == "1":
                problems.append("H3_HYPERFLOW=1 と併用不可")
            if env.get("H3_LOWVRAM") == "group":
                problems.append("H3_LOWVRAM=group と併用不可")
            if problems:
                raise ValidationError(
                    "H3_PRUNED=1 の前提条件を満たしていません: " + " / ".join(problems))
        if env.get("H3_KEEP_REF2VA") == "1" and env.get("H3_LOWVRAM") != "1":
            raise ValidationError(
                "H3_KEEP_REF2VA=1 は H3_LOWVRAM=1 が必須です(core/runner.py の起動時ガードを先取り)")
        if turbo and env.get("H3_LOWVRAM") == "group":
            raise ValidationError(
                "turbo(H3_TURBO_LORA=1)と H3_LOWVRAM=group は併用できません"
                "(README 記載の既知の非互換)")
        if env.get("H3_KEEP_TRANSFORMER") == "1":
            # core/runner.py 側の起動時ガードを先取りして 400 にする(実機確認済み):
            # H3_KEEP_TRANSFORMER=1 は LOWVRAM != group かつ(TE_DEVICE または
            # TE_PROJ)かつ VIDEO_VAE_FP16=1 が必須。
            problems = []
            if env.get("H3_LOWVRAM") == "group":
                problems.append("H3_LOWVRAM=group と併用不可")
            if not env.get("H3_TE_DEVICE") and not env.get("H3_TE_PROJ"):
                problems.append("H3_TE_DEVICE か H3_TE_PROJ の指定が必要")
            if env.get("H3_VIDEO_VAE_FP16") != "1":
                problems.append("H3_VIDEO_VAE_FP16=1 が必要")
            if problems:
                raise ValidationError(
                    "H3_KEEP_TRANSFORMER=1 の前提条件を満たしていません: "
                    + " / ".join(problems))
        # gpus(CUDA_VISIBLE_DEVICES)指定時、H3_TE_DEVICE=cuda:N の N は
        # 「可視GPU内のインデックス」なので可視枚数の範囲内でなければならない
        # (例: gpus="1" は1枚可視 → cuda:1 は存在せず起動時に落ちる)。
        visible = env.get("CUDA_VISIBLE_DEVICES")
        te_device = env.get("H3_TE_DEVICE", "")
        m = re.match(r"^cuda:(\d+)$", te_device)
        if visible is not None and m is not None:
            if int(m.group(1)) >= len(visible.split(",")):
                raise ValidationError(
                    f"H3_TE_DEVICE={te_device} は gpus={visible!r}(可視 "
                    f"{len(visible.split(','))}枚)の範囲外です。CUDA は可視GPUを "
                    "0 から再番号付けするため、例えば 2GPU分担なら gpus=\"0,1\" "
                    "(または gpus 省略)にしてください")
        # H3_DECODE_DEVICE(decode 用 GPU)も同じ可視範囲チェック(dual-realtime-ref2va 等)。
        dec_device = env.get("H3_DECODE_DEVICE", "")
        m2 = re.match(r"^cuda:(\d+)$", dec_device)
        if visible is not None and m2 is not None:
            if int(m2.group(1)) >= len(visible.split(",")):
                raise ValidationError(
                    f"H3_DECODE_DEVICE={dec_device} は gpus={visible!r}(可視 "
                    f"{len(visible.split(','))}枚)の範囲外です。2GPU 構成は "
                    "gpus=\"0,1\"(または gpus 省略)にしてください")
    if backend_name == "ltx25":
        precision = env.get("LTX25_TRANSFORMER_PRECISION")
        if precision is not None and precision not in ("nf4", "fp8", "bf16", "nvfp4"):
            raise ValidationError(
                f"LTX25_TRANSFORMER_PRECISION の値が不正です: {precision!r}"
                "(有効: nf4 / fp8 / bf16 / nvfp4)")


def catalog() -> list[dict]:
    """GET /api/v1/backends 用のカタログ。"""
    items = []
    for backend in BACKENDS.values():
        items.append({
            "name": backend.name,
            "description": backend.description,
            "port": backend.port,
            "health_path": backend.health_path,
            "default_preset": backend.default_preset,
            "presets": [
                {
                    "name": p.name,
                    "description": p.description,
                    "vram_hint": p.vram_hint,
                    "steps_default": p.steps_default,
                    "lora_default": p.lora_default,
                    "env": p.env,
                }
                for p in backend.presets.values()
            ],
            "toggles": {k: v for k, v in backend.toggles.items()},
            "overrides_policy": {
                "h3": "H3_ プレフィックスのみ",
                "ltx25": "LTX25_* / OFFLOAD_MODE / OUTPUT_DIR 等 config.py 由来キーのみ",
                "h3image": "H3IMG_ プレフィックスのみ",
            }.get(backend.name, "overrides 非対応"),
        })
    return items
