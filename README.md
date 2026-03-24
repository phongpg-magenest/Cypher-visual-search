# Cypher Visual Search

API tìm kiếm sản phẩm bằng hình ảnh cho [cypher.izysync.com](https://cypher.izysync.com) (Magento 2).
Upload ảnh → tìm sản phẩm tương tự dựa trên FashionCLIP + Qdrant.

---

## Kiến trúc

```
Magento 2 REST API
       ↓
fetch_products.py  →  data/products.json       (SKU + URL ảnh)
       ↓
embedder.py        →  data/embeddings.npz      (vector 512 chiều FashionCLIP)
                   →  data/metadata.json
       ↓
indexer.py         →  Qdrant collection
       ↓
search_api.py      →  FastAPI server (port 8010)
```

**Model sử dụng:**
- Embedding: [`patrickjohncyh/fashion-clip`](https://huggingface.co/patrickjohncyh/fashion-clip) — CLIP ViT-B/32 fine-tune trên 800K sản phẩm thời trang
- Vector DB: [Qdrant](https://qdrant.tech/)

---

## Cài đặt

### 1. Clone & cài thư viện

```bash
git clone git@github.com:phongpg-magenest/Cypher-visual-search.git
cd Cypher-visual-search

python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install transformers Pillow numpy requests requests-oauthlib \
    qdrant-client fastapi "uvicorn[standard]" python-multipart pydantic
```

### 2. Khởi động Qdrant

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
```

### 3. Lấy dữ liệu sản phẩm từ Magento 2

Sửa file `fetch_products.py`, điền OAuth credentials:

```python
CONSUMER_KEY        = "..."
CONSUMER_SECRET     = "..."
ACCESS_TOKEN        = "..."
ACCESS_TOKEN_SECRET = "..."
```

Lấy credentials tại **Magento Admin → System → Integrations → chọn integration → Edit → Integration Tokens**.

```bash
mkdir data
.venv/bin/python fetch_products.py
```

### 4. Embedding ảnh

```bash
.venv/bin/python embedder.py
# ~30 phút cho 3400 ảnh trên CPU (i3-10100)
```

### 5. Index vào Qdrant

```bash
.venv/bin/python indexer.py
```

### 6. Khởi động API server

```bash
.venv/bin/python search_api.py
# Listening on http://0.0.0.0:8010
```

---

## API

### `GET /health`

Kiểm tra trạng thái server.

**Response:**
```json
{
  "model": "patrickjohncyh/fashion-clip",
  "device": "cpu",
  "qdrant": true,
  "indexed_images": 3391
}
```

---

### `POST /search`

Tìm kiếm bằng file ảnh upload (multipart/form-data).

**Request:**

| Field | Type | Bắt buộc | Mô tả |
|-------|------|----------|-------|
| `file` | File | ✅ | File ảnh (JPEG, PNG, WEBP) |
| `top_k` | Integer | ❌ | Số kết quả trả về (mặc định: 10) |

**Ví dụ — curl:**
```bash
curl -X POST http://localhost:8010/search \
  -F "file=@product.jpg" \
  -F "top_k=10"
```

**Ví dụ — JavaScript:**
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('top_k', 10);

const res = await fetch('http://localhost:8010/search', {
  method: 'POST',
  body: formData
});
const { results } = await res.json();
```

---

### `POST /search/base64`

Tìm kiếm bằng ảnh mã hóa base64 (JSON body). Phù hợp cho frontend hoặc backend PHP của Magento 2.

**Request body (JSON):**

| Field | Type | Bắt buộc | Mô tả |
|-------|------|----------|-------|
| `image_base64` | String | ✅ | Chuỗi base64 thuần (không kèm prefix `data:image/...;base64,`) |
| `image_type` | String | ❌ | `jpeg` \| `png` \| `webp` (mặc định: `jpeg`) |
| `top_k` | Integer | ❌ | Số kết quả trả về (mặc định: 10) |

**Ví dụ — curl:**
```bash
B64=$(base64 -w 0 product.jpg)
curl -X POST http://localhost:8010/search/base64 \
  -H "Content-Type: application/json" \
  -d "{\"image_base64\":\"$B64\",\"image_type\":\"jpeg\",\"top_k\":10}"
```

**Ví dụ — JavaScript (từ FileReader):**
```javascript
const reader = new FileReader();
reader.onload = async (e) => {
  // e.target.result = "data:image/jpeg;base64,/9j/..."
  const base64 = e.target.result.split(',')[1]; // bỏ prefix

  const res = await fetch('http://localhost:8010/search/base64', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_base64: base64, image_type: 'jpeg', top_k: 10 })
  });
  const { results } = await res.json();
};
reader.readAsDataURL(file);
```

**Ví dụ — PHP (Magento 2 backend):**
```php
$base64 = base64_encode(file_get_contents($imagePath));

$client = new \GuzzleHttp\Client();
$response = $client->post('http://localhost:8010/search/base64', [
    'json' => [
        'image_base64' => $base64,
        'image_type'   => 'jpeg',
        'top_k'        => 10,
    ]
]);
$results = json_decode($response->getBody(), true)['results'];
```

---

### Response (cả 2 endpoint)

```json
{
  "results": [
    {
      "score": 0.9421,
      "sku": "24-MB01",
      "name": "Joust Duffle Bag",
      "product_url": "https://cypher.izysync.com/joust-duffle-bag.html",
      "image_url": "https://cypher.izysync.com/media/catalog/product/m/b/mb01-blue-0.jpg",
      "price": 34
    }
  ],
  "total": 10
}
```

| Field | Type | Mô tả |
|-------|------|-------|
| `score` | Float (0–1) | Độ tương đồng cosine. `1.0` = giống hệt |
| `sku` | String | SKU sản phẩm Magento 2 |
| `name` | String | Tên sản phẩm |
| `product_url` | String | URL trang sản phẩm |
| `image_url` | String | URL ảnh sản phẩm khớp |
| `price` | Number | Giá sản phẩm |

Kết quả được dedup theo SKU — sản phẩm có nhiều ảnh chỉ xuất hiện một lần.

---

## Demo UI

File `demo.html` là giao diện thử nghiệm. Chạy bằng:

```bash
.venv/bin/python -m http.server 9000
```

Mở **http://localhost:9000/demo.html** → click icon camera để tìm kiếm bằng ảnh.
