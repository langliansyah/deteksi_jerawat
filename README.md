# Website Deteksi Jerawat

Website lokal menggunakan Flask dengan tampilan HTML dan CSS terpisah. Alur analisis dan visualisasi tahapan prosesnya mengikuti notebook: CLIP memeriksa apakah gambar menampilkan kulit/wajah manusia, lalu YOLO mendeteksi lesi dan menghitung kategori Ringan, Sedang, atau Berat.

## 1. Siapkan model

Notebook menyimpan model terlatih di Google Drive pada:

`Pengolahan_citra/yolo_jerawat/best.pt`

Unduh file tersebut dari Google Drive ke komputer, lalu letakkan di:

`weights\best.pt`

Struktur folder yang diharapkan:

```text
jerawat-deteksi-yolo\
  app.py
  requirements.txt
  templates\
    index.html
  static\
    style.css
  weights\
    best.pt
```

Jika file model masih berada di Google Colab, jalankan di notebook:

```python
from google.colab import files
files.download("/content/drive/MyDrive/Pengolahan_citra/yolo_jerawat/best.pt")
```

## 2. Instal dependensi di Windows

Buka PowerShell pada folder proyek, lalu jalankan:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 3. Jalankan website

```powershell
.\.venv\Scripts\python.exe app.py
```

Buka alamat `http://127.0.0.1:5000` di browser. Untuk mengakses lewat ponsel, sambungkan komputer dan ponsel ke Wi-Fi yang sama, lalu buka `http://<IPv4-komputer>:5000` di ponsel. Tombol kamera tersedia di layar kecil dan meminta kamera belakang. Saat pertama kali memproses foto, Transformers akan mengunduh model CLIP yang digunakan notebook; koneksi internet diperlukan. Kategori dan saran hanya untuk demonstrasi, bukan diagnosis medis.
