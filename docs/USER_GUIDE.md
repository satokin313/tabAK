# tabAK 使用マニュアル

- 対象: tabAK Stage 1
- バージョン: 0.1.0
- Python: 3.11以上
- 対象: 分類モデル・言語モデル・文章生成
- 作成日: 2026-12-27
- 配布形態: GitHubソースコードからのインストール
- パッケージ情報: `pyproject.toml`（Python 3.11以上、PyTorch・NumPy・tokenizers）

---

## 1. tabAKの概要

tabAKは、共通Transformerを基盤とするPythonパッケージです。

Stage 1では、次の機能を実装しています。

1. Byte-level BPEによるテキストのトークン化
2. Transformerによる文章分類
3. Transformerによる次トークン予測型の言語モデル
4. 学習済み言語モデルによる文章生成
5. 学習・評価・チェックポイント保存
6. 学習途中からの再開
7. ローカルPythonパッケージとしての利用

### 1.1 分類モデルの入力形式

tabAKの分類モデルは、基本的に文章を入力として扱います。

表形式データを分類する場合は、数値列やカテゴリ列を直接入力するのではなく、1レコードを文章に変換してから分類器に渡します。

例えば、次のような形式です。

```text
年齢: 42
契約期間: 18か月
月額料金: 5200円
契約プラン: 標準
```

この文章をTokenizerでトークン化し、分類モデルに入力します。

表データを文章に変換する方法は、学習時と推論時で統一してください。

---

## 2. インストールと利用準備

この章では、GitHubで公開されたtabAKを取得し、Python環境へインストールする手順を説明します。

### 2.1 動作環境

| 項目 | 要件 |
|---|---|
| Python | 3.11以上 |
| OS | Python 3.11とPyTorchを利用できる環境 |
| CPU | 利用可能（処理速度はデータ量・モデル設定に依存） |
| NVIDIA GPU | PyTorchが対応するCUDA環境を別途構成した場合に利用可能 |

開発時にはPop!_OS 22.04 LTS、Python 3.11.18、PyTorch 2.15.0+cu132、NVIDIA GeForce RTX 3060 Laptop GPU（6GB）で動作確認を行いました。この構成は開発時の確認環境であり、すべてのOS・GPUで同じ性能や動作を保証するものではありません。

### 2.2 Python環境の作成

既存のPython環境との依存関係の衝突を避けるため、仮想環境を作成することを推奨します。

#### venvを使用する場合

Linux / macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Condaを利用している場合は、次のように環境を作成できます。

```bash
conda create -n tabak python=3.11 -y
conda activate tabak
python -m pip install --upgrade pip
```

### 2.3 PyTorchのインストール

tabAKの `pyproject.toml` では、実行時依存関係として `torch>=2.0` を指定しています。PyTorchはCPU版とGPU版でインストール方法が異なるため、**tabAK本体をインストールする前に**、利用環境に合ったPyTorchを選んでインストールしてください。

- **CPUで利用する場合:** PyTorch公式サイトのインストール案内で、OS・Pip・Python・CPUを選択して表示されるコマンドを実行してください。
- **NVIDIA GPUで利用する場合:** 同じ案内で、OS・Pip・Pythonおよび利用するCUDA対応構成を選択して表示されるコマンドを実行してください。GPUドライバーとPyTorchが対応していることを確認してください。

PyTorch公式インストール案内: https://pytorch.org/get-started/locally/

インストール後、次のコマンドで確認します。

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

CPU版を選んだ場合、`CUDA available: False` と表示されるのは正常です。GPU版を選んだ場合は、必要に応じてGPU名も確認してください。

### 2.4 GitHubからの取得とインストール

以下の `<OWNER>` と `<REPOSITORY>` は、公開するGitHubアカウント名とリポジトリ名に置き換えてください。

```bash
git clone https://github.com/<OWNER>/<REPOSITORY>.git
cd <REPOSITORY>
python -m pip install .
```

`pyproject.toml` に定義されているtabAKの実行時依存関係は次のとおりです。

| パッケージ | バージョン指定 | 用途 |
|---|---|---|
| PyTorch (`torch`) | `>=2.0` | Transformerモデル、学習・推論 |
| NumPy (`numpy`) | `>=1.24` | 数値計算 |
| Tokenizers (`tokenizers`) | `>=0.15` | Byte-level BPEトークナイザー |

`python -m pip install .` は、tabAK本体に加えて、`pyproject.toml` に宣言された依存パッケージをインストールします。先に公式手順でインストールしたPyTorchが `torch>=2.0` の条件を満たしていれば、その環境のPyTorchを依存関係として利用できます。CPU版・GPU版の選択はPyTorchのインストール時に行ってください。

開発者としてソースコードを編集しながら利用する場合に限り、次の編集可能モードを使用します。

```bash
python -m pip install -e .
```

一般ユーザーは通常 `python -m pip install .` を使用してください。

### 2.5 インストール確認

次のコマンドを実行します。

```bash
python -c "import tabak; print('tabAK import OK:', tabak.__file__)"
python -m pip show tabak
```

公開版のバージョンを確認するには、次を実行します。

```bash
python -c "from importlib.metadata import version; print(version('tabak'))"
```

### 2.6 JupyterLabを使用する場合（任意）

JupyterLabを利用する場合は、同じ仮想環境にJupyterLabとipykernelをインストールします。

```bash
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name tabak --display-name "Python (tabAK)"
jupyter lab
```

Notebookを開き、Kernelメニューから `Python (tabAK)` を選択してください。

Notebookからの動作確認:

```python
import torch
import tabak

print("tabAK:", tabak.__file__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
```

### 2.7 開発環境の再現情報

Stage 1の開発時に使用した環境情報は、リポジトリ内の `environment/` に記録されています。

| ファイル | 用途 |
|---|---|
| `environment/environment.yml` | 開発時のConda環境情報 |
| `environment/conda-explicit.txt` | 開発環境のCondaパッケージ構成記録 |
| `environment/pip-freeze.txt` | 開発環境のpipパッケージ構成記録 |

これらは開発環境の記録であり、一般ユーザー全員に同一環境の再現を求めるものではありません。特に `conda-explicit.txt` はOSやプラットフォームに依存する場合があるため、通常のインストールでは `pyproject.toml` に基づく手順を使用してください。

## 3. 主なAPI

### 3.1 公開されている主なクラス

```python
from tabak import (
    TabAKConfig,
    TokenizerConfig,
    ModelConfig,
    ClassifierConfig,
    TrainingConfig,
    GenerationConfig,
    TabAKTokenizer,
    TabAKModel,
    TabAKClassifier,
    TabAKLanguageModel,
    ClassificationLoss,
    LanguageModelLoss,
    Trainer,
    TextGenerator,
)
```

各クラスの役割:

| クラス | 役割 |
|---|---|
| TabAKConfig | 各種設定をまとめて管理 |
| TokenizerConfig | Tokenizerの設定 |
| ModelConfig | Transformerの設定 |
| ClassifierConfig | 分類モデルの設定 |
| TrainingConfig | 学習条件の設定 |
| GenerationConfig | 文章生成条件の設定 |
| TabAKTokenizer | テキストのトークン化 |
| TabAKModel | 共通Transformer |
| TabAKClassifier | 文章分類 |
| TabAKLanguageModel | 言語モデル |
| ClassificationLoss | 分類用損失関数 |
| LanguageModelLoss | 言語モデル用損失関数 |
| Trainer | 学習・評価 |
| TextGenerator | 文章生成 |

個々のメソッドの正確な引数は、対応する `src/tabak/` 内の実装を正とします。

### 3.2 設定クラス

初期設定を作成します。

```python
from tabak import TabAKConfig

config = TabAKConfig()
```

Stage 1の主な初期設定は次のとおりです。

| 項目 | 初期値 |
|---|---:|
| Tokenizer vocabulary size | 16,000 |
| d_model | 256 |
| n_heads | 4 |
| n_layers | 4 |
| d_ff | 1,024 |
| max_seq_len | 512 |
| dropout | 0.1 |
| 分類クラス数 | 2 |
| 分類Pooling | eos |
| batch_size | 8 |
| num_epochs | 10 |
| gradient_accumulation_steps | 4 |
| learning_rate | 0.0003 |

設定値を変更する場合は、Tokenizerとモデルの設定に矛盾が生じないようにしてください。

特に次の2点は重要です。

- Tokenizerの語彙数とモデルの語彙数を一致させる。
- Tokenizerの入力系列長とモデルの最大系列長を整合させる。

### 3.3 Tokenizer

TokenizerはByte-level BPE方式です。

主な機能:

- `train()`: 学習用文章から語彙を学習
- `encode()`: 文章をトークンIDに変換
- `encode_batch()`: 複数文章をまとめて変換
- `decode()`: トークンIDから文章を復元
- `save()`: Tokenizerを保存
- `load()`: 保存したTokenizerを読み込む

使用例:

```python
from tabak import TabAKConfig, TabAKTokenizer

config = TabAKConfig()

train_texts = [
    "この商品は品質が高い。",
    "配送が遅く、満足できなかった。",
    "価格に対して性能が良い。",
]

tokenizer = TabAKTokenizer.from_config(config.tokenizer)

tokenizer.train(
    train_texts,
    show_progress=False,
)

token_ids = tokenizer.encode(
    "この商品は品質が高い。",
    add_bos=True,
    add_eos=True,
)

print(token_ids)
print(tokenizer.decode(token_ids))
```

Tokenizerは学習後に保存し、推論時にも同じものを使用します。

学習済みモデルと別のTokenizerを組み合わせてはいけません。

同じトークンIDでも、Tokenizerが異なれば意味するトークンが異なる可能性があるためです。

### 3.4 分類モデル

分類モデルは、共通Transformerと分類用ヘッドで構成されています。

- `TabAKModel`: Transformer本体
- `TabAKClassifier`: 分類用出力層

Pooling方式は3種類あります。

| 方式 | 説明 |
|---|---|
| eos | EOSトークン位置の表現を利用 |
| mean | Paddingを除いたトークン表現の平均 |
| last | 最後の有効トークンの表現 |

Stage 1の初期設定は `eos` です。

EOS方式を使用する場合、各入力にEOSトークンが必要です。

分類モデルの出力はクラスごとのlogitsです。

予測クラスは通常、次のように取得します。

```python
predicted_class = logits.argmax(dim=-1)
```

実際のラベル名に戻すときは、学習時に保存したラベル対応表を使います。

### 3.5 言語モデル

`TabAKLanguageModel` は、共通Transformerに言語モデル用の出力層を追加したものです。

次のトークンを予測する方式で学習します。

出力は各位置における語彙ごとのlogitsです。

Stage 1ではKV cacheにも対応しています。

### 3.6 Trainer

`Trainer` は分類モデルと言語モデルの学習・評価を担当します。

主な機能:

- 学習ループ
- 評価lossの計算
- 勾配累積
- 勾配クリッピング
- Mixed Precision
- Scheduler対応
- チェックポイント保存
- 学習途中からの再開

詳細な使い方は次のサンプルを参照してください。

```text
examples/train_classifier.py
examples/train_language_model.py
```

学習途中からの再開には、専用のSamplerとDataLoaderの設定が関係します。

Stage 1の再開機能を使う場合は、既存の学習再開サンプルとテストの構成に従ってください。

### 3.7 文章生成

`TextGenerator` は学習済み言語モデルを使って文章を生成します。

Stage 1で対応している主な機能:

- Greedy生成
- Sampling
- Temperature
- Top-k
- Top-p
- Repetition penalty
- EOSによる生成停止
- KV cache

設定は `GenerationConfig` で管理します。

初期設定:

| 項目 | 値 |
|---|---:|
| max_new_tokens | 128 |
| temperature | 0.8 |
| top_k | 50 |
| top_p | 0.9 |
| repetition_penalty | 1.0 |
| do_sample | True |
| use_cache | True |

文章生成の実行例は次を参照してください。

```text
examples/generate_text.py
```

---

## 4. 入力文章の長さとトークン数

### 4.1 最大系列長は512トークン

Stage 1の標準設定は次のとおりです。

```python
max_seq_len = 512
```

これは512文字ではありません。

**512トークンが最大系列長です。**

文字数とトークン数は一致しません。

特に日本語では、文章の内容によってトークン数が変わります。

例えば、同じ100文字でも、使用する漢字・記号・英数字・単語などによってトークン数は異なります。

また、BOSやEOSなどの特殊トークンも系列長に含まれます。

### 4.2 トークン数の確認

入力文章のトークン数は、Tokenizerで実際に変換して確認してください。

```python
token_ids = tokenizer.encode(
    text,
    add_bos=True,
    add_eos=True,
)

print("トークン数:", len(token_ids))
print("最大系列長:", config.model.max_seq_len)
```

### 4.3 長文入力の注意点

Stage 1のTokenizerには、最大長を指定して文章を切り詰める機能があります。

ただし、長文を右側から単純に切り詰めると、末尾に付けたEOSが失われる可能性があります。

これは特に `pooling="eos"` の分類モデルで問題になります。

EOS方式では、各入力に有効なEOSが1個必要だからです。

そのため、Stage 1では次の点に注意してください。

- 入力文章のトークン数を確認する。
- 512トークンを超える文章を無条件に切り詰めない。
- EOS方式ではEOSが保持されていることを確認する。
- 長文を分割して分類する方式は、Stage 2以降で検討する。

### 4.4 PaddingとAttention Mask

複数文章をまとめて処理する場合、短い文章はPADトークンで埋められます。

Attention Maskでは次のように扱います。

| 値 | 意味 |
|---|---|
| 1 | 有効なトークン |
| 0 | Padding |

Paddingを含む入力では、正しいAttention Maskをモデルに渡してください。

Stage 1の `last` Poolingは右側Paddingを前提としています。

---

## 5. GPUメモリと処理量

Transformerのメモリ使用量は、次の要素に影響されます。

- モデルの大きさ
- バッチサイズ
- 入力系列長
- 学習時か推論時か

開発時にはRTX 3060 Laptop GPU（6GB）を使用しました。これは動作確認に使用した一例であり、tabAKの必須ハードウェア要件ではありません。

CPUでも利用できますが、学習や長い系列の処理では時間がかかる場合があります。GPU利用時も、データ量や他のGPUプロセスの状況によってはメモリ不足になる可能性があります。

メモリ不足が発生した場合の基本的な対処:

1. batch_sizeを小さくする。
2. max_seq_lenを必要な範囲に抑える。
3. gradient_accumulation_stepsを増やす。
4. 不要なGPUプロセスを終了する。

勾配累積は実効バッチサイズを調整できますが、1サンプルの系列長によるメモリ負荷を解消するものではありません。

---

## 6. 分類モデルを利用する際の注意点

### 6.1 学習時と推論時の前処理を統一する

表データを文章に変換する場合、次の項目を統一してください。

- 列名
- 列の順番
- 数値の表記
- 単位
- 欠損値の表現
- カテゴリ値の表記

学習時と推論時で文章形式が変わると、モデルに入力されるトークン列も変わります。

### 6.2 ラベル対応表を維持する

分類モデルはクラスIDを出力します。

例えば、次のような対応関係を維持する必要があります。

```text
0 -> negative
1 -> positive
```

学習時に保存したラベル対応表を推論時にも使用してください。

### 6.3 サンプルデータの性能について

次のCSVはプログラムの動作確認用です。

```text
data/sample_classification.csv
data/sample_classification_3class.csv
```

これらは実用性能を評価するためのデータではありません。

Stage 1で実施した小規模データによる分類実験では、検証・テストデータが非常に少なく、予測が特定のクラスに偏る結果も確認されています。

したがって、Stage 1の時点では実用的な分類精度は確認できていません。

実際の性能評価には、十分な件数を持つデータセットが必要です。

### 6.4 データ漏洩に注意する

分類性能を正しく評価するには、学習・検証・テストの分割が重要です。

特に次のようなデータでは注意してください。

- 同一レコードの重複
- 同一ユーザーの複数レコード
- 同じグループに属するデータ
- 時系列データ

学習データとテストデータに実質的に同じ情報が入らないように分割してください。

---

## 7. モデルとTokenizerの保存

分類モデルを利用する場合、次のファイルを一組として管理します。

1. 学習済みモデルcheckpoint
2. Tokenizer
3. ラベル対応表
4. 学習設定

推奨構成:

```text
checkpoints/
└── experiment_001/
    ├── model.pt
    ├── tokenizer/
    ├── label_mapping.json
    └── config.json
```

モデルだけを保存しても、Tokenizerやラベル対応表がなければ正しく推論できない場合があります。

実験ごとに保存先を分けてください。

---

## 8. Stage 1で確認できたこと

Stage 1では、以下を実装・確認しました。テスト件数はStage 1当時の記録であり、現在のリポジトリの全テストが常に同じ結果になることを保証するものではありません。

- 共通Transformer
- Tokenizer
- 分類モデル
- 言語モデル
- 文章生成
- KV cache
- チェックポイント保存・読込
- 学習途中からの再開
- Mixed Precisionを含む学習再開テスト
- ローカルPythonパッケージとしてのインストール
- JupyterLabからのimport
- Stage 1時点でのテスト33件の成功（当時のテスト結果）

ただし、これらはソフトウェア機能の動作確認です。

実データでの高い分類精度や、大規模日本語コーパスでの言語モデル性能を保証するものではありません。

---

## 9. Stage 2以降で改善・検証する項目

Stage 2では分類性能の改善を中心に検討します。

- EOS / Mean / Last Poolingの比較
- Tokenizerの語彙数や分割方法
- 入力系列長
- 学習率やScheduler
- Early stopping
- クラス不均衡への対応
- Accuracy、Balanced Accuracy、Macro F1、ROC-AUC
- 大規模データでの学習・推論
- 長文分類の方法
- 他モデルとの公平な比較

Stage 3以降では、日本語コーパスによる本格的な言語モデル学習を進めます。

---

## 10. 関連ファイル

| ファイル | 内容 |
|---|---|
| `src/tabak/__init__.py` | 公開API |
| `src/tabak/config.py` | 設定 |
| `src/tabak/tokenizer.py` | Tokenizer |
| `src/tabak/model.py` | 共通Transformer |
| `src/tabak/classifier.py` | 分類モデル |
| `src/tabak/language_model.py` | 言語モデル |
| `src/tabak/training.py` | Trainer |
| `src/tabak/generation.py` | 文章生成 |
| `src/tabak/checkpoint.py` | checkpoint |
| `examples/train_classifier.py` | 分類学習 |
| `examples/predict_classifier.py` | 分類推論 |
| `examples/train_language_model.py` | 言語モデル学習 |
| `examples/generate_text.py` | 文章生成 |
| `tests/` | テスト |
| `pyproject.toml` | パッケージ情報・インストール依存関係 |
| `README.md` | GitHubリポジトリの概要・入口 |

---

## 11. トラブルシューティング

### 11.1 `No module named 'tabak'` と表示される

インストールしたPython環境と、実行に使用しているPython環境が異なる可能性があります。次のコマンドでPythonの場所とインストール状態を確認してください。

```bash
python -c "import sys; print(sys.executable)"
python -m pip show tabak
```

仮想環境を有効にしてから、同じ環境の `python -m pip install .` を実行してください。

### 11.2 PyTorchをimportできない、またはCUDAが利用できない

PyTorch公式インストール案内で、OS・Python・CPU/GPU・CUDA構成に合ったコマンドを確認してください。CPU版をインストールした場合、CUDAが利用できないのは正常です。

### 11.3 GPUメモリ不足になる

「5. GPUメモリと処理量」を参照し、まずバッチサイズや最大系列長を小さくしてください。

---

## 12. 利用前のチェックリスト

- [ ] 学習済みモデルと同じTokenizerを使用している
- [ ] Tokenizerとモデルの語彙数が一致している
- [ ] 入力が最大系列長以内である
- [ ] EOS方式の場合、EOSが保持されている
- [ ] Paddingを使用する場合、Attention Maskを渡している
- [ ] 学習時と推論時の前処理が同じである
- [ ] 学習時のラベル対応表を使用している
- [ ] 実データで評価している
- [ ] サンプルデータの結果を実用性能と誤認していない
- [ ] 学習・推論に使用するPython環境でtabAKをインストールしている
- [ ] GPUを使用する場合、PyTorchとCUDAの対応構成を確認している


---

## 公開者向け：GitHub公開前の最終確認

この節はリポジトリ管理者向けです。公開前に確認し、公開版では必要に応じて削除してください。

- [ ] 冒頭の `<OWNER>` / `<REPOSITORY>` を実際のGitHub URLに置き換えた。
- [ ] `pyproject.toml` の `name`、`version`、`requires-python` が本文と一致している。
- [ ] `pyproject.toml` の実行時依存関係（`torch>=2.0`、`numpy>=1.24`、`tokenizers>=0.15`）と本文の記載が一致している。
- [ ] CPU版またはGPU版のPyTorchを先に導入し、その後 `python -m pip install .` を実行する手順をREADMEにも記載した。
- [ ] クリーンなPython 3.11環境で、READMEと本書の手順を最初から実行してインストールできることを確認した。
- [ ] インストール後に `import tabak` と主要APIのimportを確認した。
- [ ] 公開対象のexamples・data・docsがリポジトリに含まれていることを確認した。
- [ ] `environment/conda-explicit.txt` など、開発者のローカル環境に依存するファイルや個人パスが一般ユーザー向け手順として誤解されないようにした。
- [ ] ライセンスファイル（例: `LICENSE`）を追加し、第三者が利用・再配布できる条件を明確にした。
- [ ] READMEに概要、対応Pythonバージョン、インストール、最小利用例、ライセンス、USER_GUIDEへのリンクを記載した。
- [ ] GitHub Actions等でクリーン環境のインストールとテストを実行できることを確認した。

**重要:** `pyproject.toml` の依存関係宣言と本書のインストール手順は整合させていますが、この文書の修正だけで全OS・全GPU環境でのインストール成功を保証するものではありません。公開前に、クリーンなPython 3.11環境で本書の手順を最初から実行し、インストールと主要APIのimportを確認してください。
