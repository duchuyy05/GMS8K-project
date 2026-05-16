# Hướng Dẫn Chạy Các Loại Graph Và Xem Trên Neo4j

File này tóm tắt các lệnh cần dùng để sinh graph từ `Input/problem.txt` và xem trên Neo4j.

## 1. Các Loại Graph Hiện Có

Hệ thống hiện có 3 chế độ graph:

| Chế độ | Mục đích | Khi nào dùng |
|---|---|---|
| `display` | Graph gọn, dễ nhìn trên Neo4j | Dùng để demo, trình bày, kiểm tra nhanh đề bài |
| `reasoning` | Graph đầy đủ hơn cho suy luận/chấm bài | Dùng làm nền cho verifier phát hiện lỗi sai học sinh |
| `full` | Graph raw từ OOP/LLM parser | Dùng để debug formalizer, thường sẽ rối hơn |

## 2. Chạy Thử Không Ghi Vào Neo4j

Dùng `--dry-run` để chỉ sinh graph và ghi debug ra file:

```powershell
python .\Formalizer\build_problem_graph.py --dry-run --graph-view display
```

```powershell
python .\Formalizer\build_problem_graph.py --dry-run --graph-view reasoning
```

```powershell
python .\Formalizer\build_problem_graph.py --dry-run --graph-view full
```

Sau khi chạy, mở file:

```text
Formalizer/graph_debug.json
```

Nếu output có dòng:

```text
[info] Parser backend: ...+display-view
```

thì đang là `display graph`.

Nếu output có dòng:

```text
[info] Parser backend: ...+reasoning-view
```

thì đang là `reasoning graph`.

Nếu không có hậu tố `+display-view` hoặc `+reasoning-view`, đó là `full graph`.

## 3. Ghi Display Graph Lên Neo4j

`display` là graph nên dùng để xem trực quan vì nó gọn nhất.

```powershell
python .\Formalizer\build_problem_graph.py --graph-view display --clear
```

Ý nghĩa:

- `--graph-view display`: chọn graph gọn để nhìn trên Neo4j.
- `--clear`: xóa graph cũ trong database rồi ghi graph mới.

## 4. Ghi Reasoning Graph Lên Neo4j

`reasoning` là graph đầy đủ hơn, phù hợp cho mục tiêu chấm bài.

```powershell
python .\Formalizer\build_problem_graph.py --graph-view reasoning --clear
```

Graph này có thể có thêm các cạnh như:

```text
STARTS_FROM
SUBTRACTS
ADDS
USED_ON
PROVIDES
ABOUT
```

Vì vậy nó rối hơn `display`, nhưng hữu ích hơn cho verifier.

## 5. Ghi Full Graph Lên Neo4j

`full` là graph raw, dùng khi cần debug formalizer/OOP parser.

```powershell
python .\Formalizer\build_problem_graph.py --graph-view full --clear
```

Graph này có thể có các node/cạnh kỹ thuật:

```text
Class
INSTANCE_OF
CONTAINS_OBJECT
HAS_COMPACT_ROOT
```

Nên thường không phù hợp để demo cho người xem.

## 6. Xem Graph Trong Neo4j Browser

Sau khi chạy một lệnh không có `--dry-run`, mở Neo4j Browser và chạy:

```cypher
MATCH (n)-[r]->(m)
RETURN n, r, m
```

Nếu muốn xem riêng các quan hệ quan trọng trong `display` hoặc `reasoning`:

```cypher
MATCH (n)-[r]->(m)
WHERE type(r) IN [
  'STARTS_WITH',
  'SPENDS',
  'FRACTION_OF',
  'RECEIVES',
  'MULTIPLE_OF',
  'ASKS_FOR',
  'ADDS',
  'SUBTRACTS'
]
RETURN n, r, m
```

Nếu muốn xem danh sách node:

```cypher
MATCH (n)
RETURN labels(n) AS labels, n.name AS name, n
ORDER BY name
```

Nếu muốn xóa toàn bộ graph trong Neo4j bằng tay:

```cypher
MATCH (n)
DETACH DELETE n
```

## 7. Lệnh Nên Dùng Hằng Ngày

Kiểm tra graph gọn trước:

```powershell
python .\Formalizer\build_problem_graph.py --dry-run --graph-view display
```

Nếu ổn, ghi lên Neo4j để xem:

```powershell
python .\Formalizer\build_problem_graph.py --graph-view display --clear
```

Khi cần kiểm tra logic cho chấm bài:

```powershell
python .\Formalizer\build_problem_graph.py --dry-run --graph-view reasoning
```

Nếu reasoning graph ổn, ghi lên Neo4j:

```powershell
python .\Formalizer\build_problem_graph.py --graph-view reasoning --clear
```

## 8. Ghi Chú Về API Và Parser

Nếu `local_config.json` đang để:

```json
"parser": "hybrid_oop"
```

thì chương trình sẽ thử dùng LLM/OpenRouter trước. Nếu lỗi API, thiếu key, timeout, hoặc output không hợp lệ, nó sẽ fallback về parser rule-based.

Nếu chỉ muốn test rule-based, không gọi API:

```powershell
python .\Formalizer\build_problem_graph.py --parser semantic --dry-run --graph-view display
```

```powershell
python .\Formalizer\build_problem_graph.py --parser semantic --dry-run --graph-view reasoning
```
