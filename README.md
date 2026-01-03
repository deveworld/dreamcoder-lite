# DreamCoder Light

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> AI가 무작위 코드 생성에서 시작하여 `sum`, `product`, `length` 같은 함수형 프로그래밍의 핵심 추상화를 **스스로 재발명**하는 프로젝트

DreamCoder Light는 [DreamCoder](https://arxiv.org/abs/2006.08381) 논문의 핵심 아이디어를 경량화하여 구현한 프로젝트입니다. 뉴럴 프로그램 합성기가 [Stitch](https://github.com/mlb2251/stitch) 압축 알고리즘을 통해 반복되는 패턴을 발견하고, 이를 새로운 primitive로 등록하여 점점 더 짧은 프로그램을 작성하도록 학습합니다.

## Key Results

| Task | Before (fold 기반) | After (학습된 추상화) | 압축률 |
| ---- | ----------------- | -------------------- | ------ |
| sum | `(fold + 0 x)` | `(sum x)` | **60%** |
| product | `(fold * 1 x)` | `(product x)` | **60%** |
| length | `(fold (λ a e. (+ a 1)) 0 x)` | `(length x)` | **83%** |

### Stitch가 발견한 추상화

```lisp
fn_0: (cdr x)           ; Tail 패턴
fn_1: (fold #1 #0 x)    ; General Fold 패턴
fn_2: (cons #0 x)       ; Cons 패턴
```

## Quick Start

### Requirements

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) (권장) 또는 pip

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/dreamcoder-lite.git
cd dreamcoder-lite

# Install dependencies
uv sync

# Run tests
uv run pytest tests/ -v
```

### Usage

```bash
# 1. Generate training data
uv run python scripts/data_gen.py --count 10000 --output data/train.json

# 2. Train neural synthesizer
uv run python scripts/train.py --epochs 50

# 3. Run Stitch compression
uv run python scripts/run_stitch.py

# 4. Execute wake-sleep cycle
uv run python scripts/wake_sleep.py

# 5. Synthesize programs
uv run python scripts/synthesize.py --test-held-out
```

## Project Structure

```text
dreamcoder-lite/
├── dsl/                    # DSL Implementation
│   ├── types.py            # Int, Bool, List[Int], Arrow types
│   ├── ast.py              # Literal, Var, Lambda, App, Primitive
│   ├── primitives.py       # Built-in primitives (+, -, *, fold, ...)
│   ├── interpreter.py      # Evaluation with gas limit
│   ├── type_checker.py     # Type inference
│   ├── generator.py        # Type-directed PCFG
│   ├── debruijn.py         # De Bruijn index conversion
│   ├── sexpr.py            # S-expression serialization
│   └── abstractions.py     # Learned primitives registry
│
├── neural/                 # Neural Synthesizer
│   ├── model.py            # LSTM Encoder-Decoder + Attention
│   ├── vocab.py            # Token vocabulary
│   └── dataset.py          # PyTorch Dataset
│
├── scripts/                # Executable scripts
│   ├── data_gen.py         # Generate training data
│   ├── train.py            # Train model
│   ├── run_stitch.py       # Run Stitch compression
│   ├── synthesize.py       # Program synthesis
│   └── wake_sleep.py       # Wake-sleep cycle
│
├── tests/                  # Unit tests
│   ├── test_interpreter.py # Interpreter tests
│   ├── test_type_checker.py# Type checker tests
│   └── test_held_out.py    # 10 held-out tasks
│
├── data/                   # Generated data
│   ├── train.json          # Training dataset
│   └── stitch_output.json  # Stitch compression results
│
└── models/                 # Trained models
    └── synthesizer.pt
```

## How It Works

### Phase 1: DSL Engine

Monomorphic 함수형 DSL을 구현합니다:

- **타입**: `Int`, `Bool`, `List[Int]`, `Arrow`
- **프리미티브**: `+`, `-`, `*`, `gt`, `cons`, `car`, `cdr`, `is_empty`, `if_int`, `if_list`, `fold`
- **안전 장치**: Gas limit (1000 steps), 정수 오버플로우 방지, 리스트 크기 제한

### Phase 2: Data Generation

Type-Directed PCFG로 학습 데이터를 생성합니다:

- `fold`에 높은 가중치(3.0)를 부여하여 고차 함수 패턴 학습 유도
- Identity, Constant, Error 프로그램 필터링
- I/O 예시와 함께 JSON으로 저장

### Phase 3: Stitch Compression

[Stitch](https://github.com/mlb2251/stitch) 알고리즘으로 반복 패턴을 발견:

- 생성된 프로그램에서 공통 부분식 추출
- `(fold #1 #0 x)` 같은 General Fold 패턴 자동 발견

### Phase 4: Neural Synthesizer

LSTM Encoder-Decoder with Attention:

- **Encoder**: 양방향 LSTM으로 I/O 예시 인코딩
- **Decoder**: Attention 기반 프로그램 토큰 생성
- **Beam Search**: Top-K 디코딩으로 다중 후보 생성

### Phase 5: Wake-Sleep Cycle

추상화 발견과 재학습의 반복:

1. **Wake**: 모델로 문제 해결
2. **Sleep**: Stitch로 패턴 발견
3. **Dream**: 새 primitive로 데이터 재생성, 모델 재학습

## DSL Primitives

| Category | Primitives |
| -------- | ---------- |
| Arithmetic | `+`, `-`, `*` |
| Logic | `gt` |
| List | `cons`, `car`, `cdr`, `is_empty` |
| Control | `if_int`, `if_list` |
| HOF | `fold` |
| **Learned** | `sum`, `product`, `length` |

## Held-Out Tasks

모델이 학습 데이터에 없는 10가지 문제를 해결하면 성공:

| # | Task | Input | Output | Solution |
| - | ---- | ----- | ------ | -------- |
| 1 | sum | `[1,2,3]` | `6` | `(fold + 0 x)` |
| 2 | product | `[2,3,4]` | `24` | `(fold * 1 x)` |
| 3 | length | `[5,5,5]` | `3` | `(fold (λ a e. (+ a 1)) 0 x)` |
| 4 | max | `[3,1,4]` | `4` | `(fold (λ a e. (if_int (gt e a) e a)) ...)` |
| 5 | inc_all_sum | `[1,2]` | `5` | `(fold (λ a e. (+ a (+ e 1))) 0 x)` |
| 6 | first | `[7,8,9]` | `7` | `(car x)` |
| 7 | second | `[7,8,9]` | `8` | `(car (cdr x))` |
| 8 | sum_tail | `[1,2,3]` | `5` | `(fold + 0 (cdr x))` |
| 9 | double_sum | `[1,2]` | `6` | `(* 2 (fold + 0 x))` |
| 10 | count_pos | `[1,-2,3]` | `2` | `(fold (λ a e. (if_int (gt e 0) (+ a 1) a)) 0 x)` |

## References

- [DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning](https://arxiv.org/abs/2006.08381) (Ellis et al., PLDI 2021)
- [Stitch: Top-Down Synthesis For Library Learning](https://github.com/mlb2251/stitch) (Bowers et al., POPL 2023)

## License

MIT License - see [LICENSE](LICENSE) for details.
