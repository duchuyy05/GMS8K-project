# Huong Dan Chay Math IR

File nay chi can nho 2 cach chay chinh.

## 1. Thu Voi 1 Cau Trong `Input/problem.txt`

Dung khi ban muon test nhanh mot de bai rieng.

Buoc 1: viet de bai vao:

```text
Input/problem.txt
```

Buoc 2: chay:

```powershell
python .\ReferenceSolver\math_ir_reference_solver.py
```

Lenh nay se:

- Doc de bai tu `Input/problem.txt`.
- Goi LLM de tao IR moi.
- Ghi IR vao `Formalizer/math_ir.json`.
- Giai bai va ghi ket qua vao:
  - `ReferenceSolver/reference_steps.json`
  - `ReferenceSolver/reference_steps.yaml`

Neu da co san `Formalizer/math_ir.json` va chi muon chay lai solver, khong goi LLM:

```powershell
python .\ReferenceSolver\math_ir_reference_solver.py --reuse-ir
```

Dung `--reuse-ir` khi vua sua solver hoac khi khong muon ton API.

## 2. Chay Toan Bo Benchmark GSM8K

Dung khi muon kiem tra tat ca cau trong:

```text
Benchmark/GSM8K Benchmark.csv
```

Chay nhanh bang IR cache co san:

```powershell
python .\Benchmark\evaluate_math_ir.py --offline-cache --show-wrong 999 --show-failures 999
```

Lenh nay se:

- Doc tat ca question trong CSV.
- Doc IR tu `Benchmark/math_ir_cache/*.json`.
- Giai tung cau bang solver.
- Bao cau nao dung, cau nao sai, cau nao bi loi.

Neu muon luu report ra file:

```powershell
python .\Benchmark\evaluate_math_ir.py --offline-cache --show-wrong 999 --show-failures 999 | Tee-Object -FilePath .\Benchmark\math_ir_eval_report.txt
```

Muon chay lai LLM de parse moi tat ca cau thi bo `--offline-cache` va them `--refresh`, nhung se ton API va lau hon:

```powershell
python .\Benchmark\evaluate_math_ir.py --refresh --show-wrong 999 --show-failures 999
```

## Luu Y Quan Trong

- Cach 1 dung `Formalizer/math_ir.json`.
- Cach 2 dung `Benchmark/math_ir_cache/*.json`.
- Vi vay cung mot cau co the co 2 IR khac nhau neu mot cai la parse moi, mot cai la cache benchmark.
- Neu chi sua solver, hay chay lai benchmark bang `--offline-cache`.
- Neu sua prompt/parser LLM, can chay `--refresh` de tao IR moi.
