# novel-translate-tts

日本語の文章ページを **対訳テキスト + 文ごとの音声** に変換する、完全ローカルのパイプラインです。

> URL を取得 → 日本語を整形・分割 → ローカル LLM で **日→中・日→英** を思考連鎖（CoT）翻訳 → 話者の感情・性別でルーティングしながら **Style-Bert-VITS2** で文ごとに日本語音声を合成 → `book.json` + `book.md` + `audio/*.wav` を書き出し。

すべて手元のマシンで動きます。テキスト生成は [Ollama](https://ollama.com)、音声はローカルの [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2) サーバー。クラウド API も従量課金もありません。

English: [README.md](README.md).

## 「LLM をループで呼ぶだけ」ではない理由

文芸翻訳が崩れるのは一文単位ではなく **一貫性** です。本パイプラインはそこに労力を割きます。

- **思考連鎖（CoT）翻訳。** 推論モデル（例: Qwen QwQ）が `<think>` でまず考え、その後に構造化 JSON `{translation, confidence, emotion, gender, notes}` を出力します。
- **用語集 + 登場人物名簿。** 固有名詞は作品全体で訳語を一つに固定。名簿は一度だけ構築し（日本語版 Wikipedia「登場人物」節を事前情報 + 全文をチャンク抽出してチャンク横断の性別投票 + 別名・敬称の統合）、各文に注入して話者性別を安定させます。
- **決定的な品質ゲート、その後にモデルでフォールバック。** 各訳文を **モデルコストゼロ** で検査し（かな残留・繁体字・空・暴走リピート）、疑わしい文だけが校閲と複数候補投票に進みます。自信があり問題のない文は追加処理をスキップします。
- **感情・性別でルーティングする TTS。** 翻訳が出した文ごとの `emotion`/`gender` で音声を選択：台詞 → 男声/女声 + 感情に対応したスタイル、地の文 → 固定のナレーション音声。
- **再開可能。** 進捗（翻訳・用語集・名簿）は作品ごとに `state/` に保存。再実行すると途中から続行し、再翻訳しません。
- **インライン or キュー方式の TTS。** 既定はプロセス内合成（追加サービス不要）。Redis Streams キューと自己回復するワーカープールでスケールアウトも可能です。

## アーキテクチャ

```
URL
 │  sources/web.py        HTML 取得、script/ふりがなを除去、本文テキストを抽出
 ▼
生テキスト
 │  segment/japanese.py   ルビ/注記を整形、章→段落→文に分割
 ▼                        （長すぎる文は文節境界で強制分割）
文の列
 │  translate/qwen_cot.py 用語集 + 名簿（sources/wikipedia.py の web 事前情報）
 │  (Ollama LLM)          文ごとに CoT で 日→中 / 日→英、品質ゲート + 投票
 ▼
翻訳済みの文（+ emotion, gender）
 │  tts/  (Style-Bert-VITS2)   音声ルーティング → 文ごとに日本語音声を合成
 ▼                             インライン、または Redis キュー + ワーカープール
out/<work>/
 ├── book.json   構造化: meta + 章/段落/文 {ja, zh, en, emotion, gender, audio}
 ├── book.md     人間が読む用
 └── audio/NNNNN.wav
```

## 必要要件

- **Python 3.9+** と `requests`（唯一の必須依存）。
- ローカルで動く **[Ollama](https://ollama.com)** とプル済みモデル。推論モデルが最適です：
  ```bash
  ollama pull qwq:32b      # 好みの指示モデルでも可。OLLAMA_MODEL で指定
  ```
- **任意 — TTS:** `model_assets/` に音声モデルを置いたローカルの [Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2)。`TTS_PROVIDER=sbv2` のときのみ必要。
- **任意 — キュー方式:** Redis サーバーと `pip install redis`。`TTS_MODE=queue` のときのみ必要。

32B の推論モデルや TTS 専用 GPU があれば快適ですが必須ではありません。手元のハードで動く Ollama モデルを使い、TTS を無効（`stub`）にすれば対訳テキストだけ得られます。

## インストール

```bash
git clone <your-fork-url> novel-translate-tts
cd novel-translate-tts
pip install -r requirements.txt      # もしくは: pip install requests
cp .env.example .env                 # その後お好みで編集
```

## 使い方

```bash
# 1 ページを翻訳 → ./out（TTS は .env の TTS_PROVIDER / TTS_MODE に従う）
python scripts/run.py process --url https://demo.com/some-novel

# お試し: 最初の 20 文だけ
python scripts/run.py process --url https://demo.com/some-novel --max-sentences 20

# 著者名を渡すと名簿の事前情報が当たりやすい
python scripts/run.py process --url https://demo.com/some-novel --author "夏目漱石"

# 複数 URL（1 行 1 件、# で始まる行は無視）
python scripts/run.py batch --urls-file urls.txt

# 1 文だけ TTS をテスト
python scripts/run.py tts "こんにちは" --out sample.wav

# 接続/環境チェック（ollama, SBV2, Wikipedia）
python scripts/run.py selftest
```

作品ごとの出力は `out/<source>_<title>_<id>/` に `book.json` / `book.md` / `audio/` として保存されます。

> `demo.com` は単なるプレースホルダです。本文が日本語の任意のページを `--url` に指定してください。抽出はヒューリスティック（ページ全体を 1 章として扱う）なので、特定サイト向けには `sources/web.py` のブロックタグ集合を調整するとよいです。

## TTS: インライン vs キュー

| モード | 設定 | Redis 必要? | 向いている用途 |
|---|---|---|---|
| `inline`（既定） | `TTS_MODE=inline` | 不要 | 追加設定ゼロで音声を得る |
| `queue` | `TTS_MODE=queue` | 必要 | 複数 SBV2 インスタンスで並列合成 |

キュー方式では、プール（N 個の Style-Bert-VITS2 インスタンス + N 個のワーカーを各自のポート/cwd で起動し、落ちた子は再起動）を立ち上げます：

```bash
TTS_PROVIDER=sbv2 TTS_MODE=queue python scripts/tts_pool.py
# 別シェルで process / batch を実行。文がキューに入り並列に合成されます。
```

どちらのモードも冪等で、`.wav` が既に存在する文はスキップされます。再実行は欠けた分だけ埋めます。

## 設定

すべて環境変数で制御します。注釈付きの全項目は [.env.example](.env.example) を参照。よく触る項目：

- `OLLAMA_MODEL` — 翻訳に使う Ollama モデル。
- `TTS_PROVIDER`（`stub`|`sbv2`）と `TTS_MODE`（`inline`|`queue`）。
- `SBV2_MODEL_NARRATION` / `SBV2_MODEL_FEMALE` / `SBV2_MODEL_MALE` — 音声ルーティングに使う `model_assets` のディレクトリ名。
- `SBV2_CUDA_DEVICE` — TTS を別 GPU に固定し、LLM と VRAM を奪い合わないようにする。
- `TRANSLATE_CONCURRENCY` — Ollama サーバーの `OLLAMA_NUM_PARALLEL` と揃える。

## ライセンスと責任ある利用

本リポジトリのソースコードは MIT ライセンスです（[LICENSE](LICENSE) 参照）。連携先は MIT の対象外で、それぞれの規約に従う必要があります：

- **Style-Bert-VITS2**（ローカル TTS サーバー）は AGPL-3.0。本プロジェクトはその HTTP API を呼ぶだけで、コードの同梱・改変は行いません。
- SBV2 に読み込む **音声モデル**（例: JVNV コーパス）は独自の規約（多くは CC BY-SA）。合成音声を配布する場合は、使った音声の表示・継承（share-alike）条件に従ってください。
- Ollama で動かす **LLM** には独自のモデルライセンスがあります。
- **取得するテキスト** には著作権がある場合があります。利用する権利のあるコンテンツ（パブリックドメイン作品や自分のテキスト）のみを処理してください。

## 謝辞

- アクセント制御付きの高品質なローカル日本語 TTS、[Style-Bert-VITS2](https://github.com/litagin02/Style-Bert-VITS2)。
- 手軽なローカル LLM サービング、[Ollama](https://ollama.com)。
