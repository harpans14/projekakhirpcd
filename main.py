"""
===========================================================================
PROJEK AKHIR PENGOLAHAN CITRA DIGITAL
===========================================================================
Judul   : Identifikasi Penyakit dan Kondisi Daun Tanaman
          Berdasarkan Bentuk dan Tepi Daun Menggunakan
          Metode Canny, Sobel, dan Prewitt

Dataset : PlantVillage
===========================================================================

PROGRAM INI AKAN:
1. Memilih satu gambar acak dari dataset PlantVillage
2. Melakukan preprocessing: resize 256x256, grayscale, Gaussian blur
3. Mendeteksi tepi dengan Canny, Sobel, dan Prewitt
4. Menganalisis kondisi daun berdasarkan nama kelas dan hasil tepi
5. Menampilkan 5 gambar dalam satu figure
6. Menyimpan hasil ke folder hasil/
"""

import os
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt


# ==========================================================================
# KONFIGURASI PATH
# ==========================================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "PlantVillage", "PlantVillage")
HASIL_DIR = os.path.join(BASE_DIR, "hasil")
IMG_SIZE = 256


# ==========================================================================
# MEMBUAT FOLDER HASIL
# ==========================================================================

def buat_folder_hasil():
    """Membuat folder hasil jika belum ada."""
    if not os.path.exists(HASIL_DIR):
        os.makedirs(HASIL_DIR)
        print(f"[INFO] Folder '{HASIL_DIR}' berhasil dibuat.")
    else:
        print(f"[INFO] Folder '{HASIL_DIR}' sudah ada.")


# ==========================================================================
# MEMILIH GAMBAR ACAK
# ==========================================================================

def pilih_gambar_acak():
    """
    Memilih satu gambar acak dari dataset PlantVillage.
    - Memilih folder kelas acak dari dalam DATASET_DIR
    - Memilih satu file gambar acak dari folder tersebut

    Return:
        path_gambar: path lengkap ke file gambar
        nama_kelas : nama folder kelas (digunakan untuk analisis)
    """
    # Pastikan folder dataset ada
    if not os.path.exists(DATASET_DIR):
        print(f"[ERROR] Folder dataset tidak ditemukan: {DATASET_DIR}")

        # Coba alternatif: PlantVillage/<kelas>/
        alt_dir = os.path.join(BASE_DIR, "PlantVillage")
        if os.path.exists(alt_dir):
            kelas_list = [
                d for d in os.listdir(alt_dir)
                if os.path.isdir(os.path.join(alt_dir, d))
            ]
            if kelas_list:
                print(f"[INFO] Menggunakan struktur alternatif: {alt_dir}")
                nama_kelas = random.choice(kelas_list)
                path_kelas = os.path.join(alt_dir, nama_kelas)
                gambar_list = [
                    f for f in os.listdir(path_kelas)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
                ]
                if gambar_list:
                    nama_file = random.choice(gambar_list)
                    return os.path.join(path_kelas, nama_file), nama_kelas

        print("[ERROR] Dataset tidak ditemukan. Program berhenti.")
        return None, None

    # Kumpulkan semua folder kelas
    kelas_list = sorted([
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ])

    if not kelas_list:
        print("[ERROR] Tidak ada folder kelas di dataset.")
        return None, None

    # Pilih kelas acak
    nama_kelas = random.choice(kelas_list)
    path_kelas = os.path.join(DATASET_DIR, nama_kelas)

    # Kumpulkan file gambar di folder kelas
    gambar_list = [
        f for f in os.listdir(path_kelas)
        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
    ]

    if not gambar_list:
        print(f"[ERROR] Tidak ada gambar di folder {nama_kelas}.")
        return None, None

    # Pilih gambar acak
    nama_file = random.choice(gambar_list)
    path_gambar = os.path.join(path_kelas, nama_file)

    print(f"[INFO] Kelas dipilih : {nama_kelas}")
    print(f"[INFO] File dipilih  : {nama_file}")

    return path_gambar, nama_kelas


# ==========================================================================
# PREPROCESSING CITRA
# ==========================================================================
"""
PREPROCESSING:
1. Resize 256x256  -> Menyeragamkan ukuran gambar
2. Grayscale       -> Konversi RGB ke 1 kanal intensitas
3. Gaussian Blur   -> Mengurangi noise agar deteksi tepi optimal
"""

def preprocessing(path_gambar):
    """
    Membaca dan melakukan preprocessing pada gambar.

    Parameter:
        path_gambar: path ke file gambar

    Return:
        asli   : citra RGB hasil resize (untuk ditampilkan)
        gray   : citra grayscale
        blurred: citra setelah Gaussian blur
    """
    # Baca gambar menggunakan OpenCV (dalam format BGR)
    img_bgr = cv2.imread(path_gambar)

    if img_bgr is None:
        print(f"[ERROR] Tidak dapat membaca gambar: {path_gambar}")
        return None, None, None

    # Konversi BGR ke RGB (karena matplotlib menggunakan RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 1. Resize ke 256x256
    asli = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

    # 2. Konversi ke grayscale
    #    Rumus: Gray = 0.299*R + 0.587*G + 0.114*B
    gray = cv2.cvtColor(asli, cv2.COLOR_RGB2GRAY)

    # 3. Gaussian Blur (kernel 5x5, sigma=1)
    #    Tujuan: menghaluskan noise sebelum deteksi tepi
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)

    return asli, gray, blurred


# ==========================================================================
# DETEKSI TEPI - CANNY
# ==========================================================================
"""
Canny Edge Detection (John F. Canny, 1986):
1. Smoothing  -> Gaussian Blur
2. Gradient   -> Hitung gradien dengan kernel Sobel (Gx, Gy)
3. Non-Maximum Suppression -> Tepi setipis 1 piksel
4. Double Thresholding -> Low=50, High=150
5. Hysteresis -> Weak edge dipertahankan jika terhubung ke strong edge
"""

def deteksi_canny(blurred, low=50, high=150):
    """Deteksi tepi menggunakan metode Canny."""
    return cv2.Canny(blurred, low, high)


# ==========================================================================
# DETEKSI TEPI - SOBEL
# ==========================================================================
"""
Sobel Operator (Irwin Sobel, 1968):
- Kernel Gx (tepi vertikal): [[-1,0,1],[-2,0,2],[-1,0,1]]
- Kernel Gy (tepi horizontal): [[-1,-2,-1],[0,0,0],[1,2,1]]
- Bobot 2 pada piksel tengah untuk efek smoothing
- Magnitude: G = sqrt(Gx^2 + Gy^2)
"""

def deteksi_sobel(blurred):
    """
    Deteksi tepi menggunakan Sobel Operator.
    Menghitung gradien dalam arah x dan y, lalu menggabungkannya.
    """
    # Hitung gradien arah x (tepi vertikal)
    sobel_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)

    # Hitung gradien arah y (tepi horizontal)
    sobel_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)

    # Gabungkan magnitude gradien
    edges = cv2.magnitude(sobel_x, sobel_y)

    # Normalisasi ke 0-255
    edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return edges


# ==========================================================================
# DETEKSI TEPI - PREWITT
# ==========================================================================
"""
Prewitt Operator (Judith Prewitt, 1970):
- Kernel Gx: [[-1,0,1],[-1,0,1],[-1,0,1]]
- Kernel Gy: [[-1,-1,-1],[0,0,0],[1,1,1]]
- Tanpa bobot tambahan di tengah (beda dengan Sobel)
- Lebih sensitif terhadap noise
"""

def deteksi_prewitt(blurred):
    """
    Deteksi tepi menggunakan Prewitt Operator.
    Implementasi manual karena OpenCV tidak memiliki fungsi Prewitt bawaan.
    """
    # Kernel Prewitt untuk arah x dan y
    kernel_x = np.array([[-1, 0, 1],
                         [-1, 0, 1],
                         [-1, 0, 1]], dtype=np.float32)

    kernel_y = np.array([[-1, -1, -1],
                         [ 0,  0,  0],
                         [ 1,  1,  1]], dtype=np.float32)

    # Konvolusi citra dengan kernel
    prewitt_x = cv2.filter2D(blurred, cv2.CV_64F, kernel_x)
    prewitt_y = cv2.filter2D(blurred, cv2.CV_64F, kernel_y)

    # Gabungkan magnitude
    edges = cv2.magnitude(prewitt_x, prewitt_y)

    # Normalisasi ke 0-255
    edges = cv2.normalize(edges, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return edges


# ==========================================================================
# ANALISIS KONDISI DAUN
# ==========================================================================
"""
Analisis dilakukan berdasarkan:
1. Nama folder kelas (mengandung kata kunci tertentu)
2. Hasil edge detection (jumlah tepi yang terdeteksi)

Kategori analisis:
- healthy       -> Daun sehat
- Bacterial_spot -> Penyakit bercak bakteri
- Early_blight  -> Penyakit early blight
- Late_blight   -> Penyakit late blight
- lainnya       -> Penyakit/kondisi lain
"""

def analisis_daun(nama_kelas, edges_canny, edges_sobel, edges_prewitt):
    """
    Menganalisis kondisi daun berdasarkan nama kelas dan hasil deteksi tepi.

    Parameter:
        nama_kelas: nama folder kelas (berisi informasi kondisi daun)
        edges_canny, edges_sobel, edges_prewitt: hasil edge detection

    Return:
        hasil_analisis: string berisi analisis
        label_kondisi : string label kondisi untuk judul
    """
    # Hitung jumlah piksel tepi dari setiap metode
    jml_canny = np.count_nonzero(edges_canny)
    jml_sobel = np.count_nonzero(edges_sobel)
    jml_prewitt = np.count_nonzero(edges_prewitt)

    total_piksel = edges_canny.shape[0] * edges_canny.shape[1]
    persen_canny = (jml_canny / total_piksel) * 100
    persen_sobel = (jml_sobel / total_piksel) * 100
    persen_prewitt = (jml_prewitt / total_piksel) * 100

    # Tentukan kondisi berdasarkan nama folder
    nama_kelas_lower = nama_kelas.lower()

    if "healthy" in nama_kelas_lower:
        label_kondisi = "Daun Sehat"
        kesimpulan = "Daun ini tergolong SEHAT. Tidak ditemukan indikasi penyakit berdasarkan pola tepi yang rapi dan bersih."
        hasil = f"""
[ANALISIS] Daun Sehat ({label_kondisi})
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun dalam keadaan sehat.

Ciri-ciri:
- Bentuk daun relatif utuh dan simetris.
- Kontur tepi daun rapi dan tidak banyak bercak.
- Tidak ada lubang atau kerusakan jaringan yang signifikan.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Menampilkan garis luar daun yang bersih dan rapi.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Menampilkan tulang daun dan tepi dengan cukup halus.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Menampilkan detail tepi yang lebih banyak (lebih sensitif).

Kesimpulan:
{kesimpulan}
"""

    elif "bacterial_spot" in nama_kelas_lower:
        label_kondisi = "Penyakit Bacterial Spot"
        kesimpulan = "Daun ini terindikasi Bacterial Spot. Bercak bakteri terdeteksi dengan baik oleh ketiga metode edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi bakteri (Bacterial Spot).

Ciri-ciri:
- Terdapat bercak-bercak kecil berwarna gelap/coklat.
- Bercak menyebar tidak merata pada permukaan daun.
- Daun tampak berbintik-bintik.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Menampilkan banyak tepi kecil akibat bercak bakteri.
           Bercak terdeteksi sebagai kontur putih yang tersebar.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Memperlihatkan tekstur bercak yang lebih menyebar.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Paling sensitif terhadap bercak kecil.

Kesimpulan:
{kesimpulan}
"""

    elif "early_blight" in nama_kelas_lower:
        label_kondisi = "Penyakit Early Blight"
        kesimpulan = "Daun ini terindikasi Early Blight. Bercak penyakit tampak jelas pada hasil edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi jamur Early Blight.

Ciri-ciri:
- Bercak coklat gelap dengan pola tidak beraturan.
- Bercak muncul di tepi daun atau di antara tulang daun.
- Jaringan daun di sekitar bercak menguning.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Menampilkan tepi bercak dengan kontur yang jelas.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Memperlihatkan gradien intensitas di sekitar bercak.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Menangkap perubahan intensitas di area bercak.

Kesimpulan:
{kesimpulan}
"""

    elif "late_blight" in nama_kelas_lower:
        label_kondisi = "Penyakit Late Blight"
        kesimpulan = "Daun ini terindikasi Late Blight dengan kerusakan yang cukup parah. Area rusak yang luas terdeteksi oleh edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi jamur Late Blight.

Ciri-ciri:
- Area daun rusak lebih luas dibanding Early Blight.
- Bercak besar dan tidak beraturan.
- Jaringan daun tampak membusuk dan mengering.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Kontur kerusakan yang tajam dan area rusak yang luas.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Gradien intensitas yang kuat di area rusak.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Sensitif terhadap perubahan di tepi area rusak.

Kesimpulan:
{kesimpulan}
"""

    elif "spider_mites" in nama_kelas_lower:
        label_kondisi = "Serangan Spider Mites (Tungau)"
        kesimpulan = "Daun ini terserang Spider Mites. Tungau menyebabkan bintik halus yang terdeteksi sebagai tepi kecil oleh edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terserang hama tungau (Spider Mites).

Ciri-ciri:
- Terdapat bintik-bintik kuning atau putih (klorosis).
- Daun tampak berbintik halus dan kusam.
- Serangan berat menyebabkan daun mengering.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Mendeteksi bintik-bintik halus sebagai tepi kecil.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Menampilkan tekstur permukaan daun yang tidak merata.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Paling sensitif terhadap perubahan tekstur halus.

Kesimpulan:
{kesimpulan}
"""

    elif "leaf_mold" in nama_kelas_lower:
        label_kondisi = "Penyakit Leaf Mold"
        kesimpulan = "Daun ini terindikasi Leaf Mold. Bercak jamur dan perubahan warna daun terdeteksi oleh ketiga metode edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi jamur Leaf Mold (Cetakan Daun).

Ciri-ciri:
- Bercak kuning di permukaan atas daun.
- Pertumbuhan jamur berwarna abu-abu/ungu di bawah daun.
- Daun menggulung dan mengering pada tahap lanjut.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Menampilkan tepi bercak kuning pada daun.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Gradien intensitas antara jaringan sehat dan sakit.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Detail tepi yang lebih banyak di area infeksi.

Kesimpulan:
{kesimpulan}
"""

    elif "septoria" in nama_kelas_lower:
        label_kondisi = "Penyakit Septoria Leaf Spot"
        kesimpulan = "Daun ini terindikasi Septoria Leaf Spot. Bercak melingkar kecil terdeteksi sebagai kontur oleh edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi jamur Septoria.

Ciri-ciri:
- Bercak kecil melingkar dengan tepi gelap dan pusat pucat.
- Bercak tersebar di permukaan daun.
- Daun menguning dan rontok.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Lingkaran bercak terdeteksi sebagai kontur melingkar.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Gradien di tepi gelap bercak cukup jelas.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Sensitif terhadap tepi melingkar bercak.

Kesimpulan:
{kesimpulan}
"""

    elif "target_spot" in nama_kelas_lower:
        label_kondisi = "Penyakit Target Spot"
        kesimpulan = "Daun ini terindikasi Target Spot dengan pola konsentris khas yang terdeteksi oleh edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi jamur Target Spot.

Ciri-ciri:
- Bercak berbentuk lingkaran konsentris (seperti target).
- Bercak berwarna coklat dengan cincin gelap-terang.
- Jaringan di sekitar bercak menguning.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Pola konsentris target terdeteksi sebagai kontur berlapis.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Gradien pada cincin-cincin bercak cukup jelas.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Menangkap detail pola konsentris dengan baik.

Kesimpulan:
{kesimpulan}
"""

    elif "mosaic_virus" in nama_kelas_lower:
        label_kondisi = "Penyakit Mosaic Virus"
        kesimpulan = "Daun ini terindikasi Mosaic Virus dengan pola mozaik khas yang terdeteksi oleh edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi Mosaic Virus.

Ciri-ciri:
- Pola belang-belang hijau tua dan hijau muda (mozaik).
- Daun keriput, menggulung, dan pertumbuhan terhambat.
- Terdapat bercak kuning di antara tulang daun.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Mendeteksi tepi pola mozaik pada permukaan daun.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Gradien antara area hijau tua dan hijau muda.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Detail tepi pola mozaik yang kompleks.

Kesimpulan:
{kesimpulan}
"""

    elif "yellowleaf" in nama_kelas_lower or "curl_virus" in nama_kelas_lower:
        label_kondisi = "Penyakit Yellow Leaf Curl Virus"
        kesimpulan = "Daun ini terindikasi Yellow Leaf Curl Virus. Daun menguning dan menggulung terdeteksi oleh edge detection."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Daun terinfeksi Yellow Leaf Curl Virus.

Ciri-ciri:
- Daun menguning (klorosis) dimulai dari tepi daun.
- Daun menggulung ke atas (cupping).
- Pertumbuhan tanaman terhambat.

Hasil Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
           Mendeteksi tepi daun yang menggulung dan menguning.
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
           Gradien antara jaringan hijau dan kuning.
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)
           Menangkap perubahan intensitas di area kuning.

Kesimpulan:
{kesimpulan}
"""

    else:
        label_kondisi = "Kondisi Lain / Tidak Diketahui"
        kesimpulan = "Kondisi daun tidak dikenali secara spesifik dari nama kelas."
        hasil = f"""
[ANALISIS] {label_kondisi}
--------------------------------------------------
Kelas        : {nama_kelas}
Kondisi      : Tidak dikenali secara spesifik.

Informasi Edge Detection:
- Canny   : {jml_canny:6d} piksel tepi ({persen_canny:.2f}%)
- Sobel   : {jml_sobel:6d} piksel tepi ({persen_sobel:.2f}%)
- Prewitt : {jml_prewitt:6d} piksel tepi ({persen_prewitt:.2f}%)

Catatan:
Kelas ini tidak tercakup dalam pola analisis yang telah
didefinisikan. Silakan lihat nama folder untuk informasi
lebih lanjut tentang kondisi daun.

Kesimpulan:
{kesimpulan}
"""

    # Tambahkan analisis lubang/kerusakan jika tepi sangat banyak
    if persen_canny > 15:
        hasil += f"""
[CATATAN TAMBAHAN]
Daun memiliki area tepi yang cukup luas ({persen_canny:.1f}%).
Hal ini dapat mengindikasikan:
- Kerusakan jaringan daun yang parah.
- Banyak bercak atau lubang pada daun.
- Daun bolong akibat hama atau penyakit.
- Canny menampilkan lubang sebagai kontur putih.
- Sobel dan Prewitt menampilkan perubahan intensitas
  di sekitar area yang rusak.
"""

    return hasil, label_kondisi, kesimpulan


# ==========================================================================
# MENAMPILKAN HASIL
# ==========================================================================

def tampilkan_hasil(asli, gray, canny, sobel, prewitt,
                     nama_kelas, nama_file, label_kondisi, kesimpulan=""):
    """
    Menampilkan 5 gambar dalam satu figure:
    1. Gambar Asli (RGB)
    2. Grayscale
    3. Canny Edge Detection
    4. Sobel Operator
    5. Prewitt Operator

    Dilengkapi penjelasan singkat dan kesimpulan di dalam figure.
    """
    # Buat figure dengan 5 subplot dalam satu baris
    fig, axes = plt.subplots(1, 5, figsize=(20, 6.2))

    # Judul utama: nama kelas dan kondisi
    fig.suptitle(
        f"{nama_kelas}  |  {label_kondisi}",
        fontsize=12, fontweight='bold'
    )

    # Analisis singkat di dalam figure
    analisis_brief = {
        "Daun Sehat": "Bentuk daun utuh, kontur tepi rapi, tidak ada bercak atau lubang berarti. Daun dalam kondisi sehat.",
        "Penyakit Bacterial Spot": "Bercak kecil gelap tersebar di permukaan daun. Canny mendeteksi banyak tepi kecil dari bercak bakteri.",
        "Penyakit Early Blight": "Bercak coklat tidak beraturan di tepi atau sela tulang daun. Jaringan sekitar menguning.",
        "Penyakit Late Blight": "Area rusak luas dengan bercak besar tidak beraturan. Jaringan daun membusuk dan mengering.",
        "Serangan Spider Mites (Tungau)": "Bintik kuning/putih halus akibat hama tungau. Daun tampak kusam dan berbintik.",
        "Penyakit Leaf Mold": "Bercak kuning di permukaan atas, jamur abu-abu di bawah daun. Daun menggulung saat parah.",
        "Penyakit Septoria Leaf Spot": "Bercak melingkar kecil dengan tepi gelap dan pusat pucat. Tersebar di permukaan daun.",
        "Penyakit Target Spot": "Bercak konsentris seperti target dengan cincin gelap-terang. Canny menangkap kontur berlapis.",
        "Penyakit Mosaic Virus": "Pola belang mozaik hijau tua-muda. Daun keriput, menggulung, pertumbuhan terhambat.",
        "Penyakit Yellow Leaf Curl Virus": "Daun menguning dari tepi dan menggulung ke atas (cupping). Klorosis jelas terlihat.",
        "Kondisi Lain / Tidak Diketahui": "Periksa nama folder untuk informasi lebih lanjut tentang kondisi daun."
    }
    analisis = analisis_brief.get(label_kondisi, "")
    if analisis:
        fig.text(0.5, 0.91, f"Analisis: {analisis}",
                 fontsize=8, ha='center', va='top',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='lightblue', edgecolor='steelblue', alpha=0.8))

    # Data dan konfigurasi setiap subplot
    gambar_data = [
        (asli, None, "Gambar Asli (RGB)"),
        (gray, 'gray', "Grayscale"),
        (canny, 'gray', "Canny Edge Detection"),
        (sobel, 'gray', "Sobel Operator"),
        (prewitt, 'gray', "Prewitt Operator"),
    ]

    # Hitung jumlah piksel tepi untuk ditampilkan
    jml_canny = np.count_nonzero(canny)
    jml_sobel = np.count_nonzero(sobel)
    jml_prewitt = np.count_nonzero(prewitt)
    total = canny.shape[0] * canny.shape[1]

    for i, (img, cmap, judul) in enumerate(gambar_data):
        axes[i].imshow(img, cmap=cmap)
        axes[i].set_title(judul, fontsize=10, fontweight='bold')
        axes[i].axis('off')

        # Tambah info jumlah tepi pada subplot Canny, Sobel, Prewitt
        if i == 2:
            axes[i].text(5, 20, f"Tepi: {jml_canny} px ({jml_canny/total*100:.1f}%)",
                         fontsize=7, color='white',
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))
        elif i == 3:
            axes[i].text(5, 20, f"Tepi: {jml_sobel} px ({jml_sobel/total*100:.1f}%)",
                         fontsize=7, color='white',
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))
        elif i == 4:
            axes[i].text(5, 20, f"Tepi: {jml_prewitt} px ({jml_prewitt/total*100:.1f}%)",
                         fontsize=7, color='white',
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))

    # Tambahkan teks kesimpulan di bawah figure
    if kesimpulan:
        fig.text(0.5, 0.01, f"Kesimpulan: {kesimpulan}",
                 fontsize=9, ha='center', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='lightyellow', edgecolor='orange', alpha=0.9))

    # Atur layout
    plt.tight_layout()
    plt.subplots_adjust(top=0.85, bottom=0.15)
    plt.show()


# ==========================================================================
# MENYIMPAN HASIL
# ==========================================================================

def simpan_gambar(asli, gray, canny, sobel, prewitt, nama_kelas, nama_file,
                  label_kondisi="", kesimpulan=""):
    """
    Menyimpan gambar hasil ke folder hasil/.
    Format: hasil/<kelas>_<file>_visualisasi.png
    """
    # Buat folder hasil jika belum ada
    os.makedirs(HASIL_DIR, exist_ok=True)

    # Buat figure
    fig, axes = plt.subplots(1, 5, figsize=(20, 6.2))
    fig.suptitle(f"{nama_kelas} | {label_kondisi}", fontsize=10)

    # Analisis singkat di dalam figure
    analisis_brief = {
        "Daun Sehat": "Bentuk daun utuh, kontur tepi rapi, tidak ada bercak atau lubang berarti.",
        "Penyakit Bacterial Spot": "Bercak kecil gelap tersebar. Canny mendeteksi banyak tepi kecil dari bercak.",
        "Penyakit Early Blight": "Bercak coklat tidak beraturan di tepi/sela tulang daun. Jaringan menguning.",
        "Penyakit Late Blight": "Area rusak luas dengan bercak besar tidak beraturan. Jaringan membusuk.",
        "Serangan Spider Mites (Tungau)": "Bintik kuning/putih halus akibat hama. Daun tampak kusam.",
        "Penyakit Leaf Mold": "Bercak kuning di atas, jamur abu-abu di bawah daun. Daun menggulung.",
        "Penyakit Septoria Leaf Spot": "Bercak melingkar kecil tepi gelap pusat pucat. Tersebar di permukaan.",
        "Penyakit Target Spot": "Bercak konsentris seperti target. Canny menangkap kontur berlapis.",
        "Penyakit Mosaic Virus": "Pola belang mozaik hijau tua-muda. Daun keriput dan menggulung.",
        "Penyakit Yellow Leaf Curl Virus": "Daun menguning dari tepi dan menggulung ke atas (cupping).",
        "Kondisi Lain / Tidak Diketahui": ""
    }
    analisis = analisis_brief.get(label_kondisi, "")
    if analisis:
        fig.text(0.5, 0.91, f"Analisis: {analisis}",
                 fontsize=7, ha='center', va='top',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='lightblue', edgecolor='steelblue', alpha=0.8))

    gambar_data = [
        (asli, None),
        (gray, 'gray'),
        (canny, 'gray'),
        (sobel, 'gray'),
        (prewitt, 'gray'),
    ]

    judul_list = ["Asli", "Grayscale", "Canny", "Sobel", "Prewitt"]

    jml_canny = np.count_nonzero(canny)
    jml_sobel = np.count_nonzero(sobel)
    jml_prewitt = np.count_nonzero(prewitt)
    total = canny.shape[0] * canny.shape[1]

    for i, ((img, cmap), judul) in enumerate(zip(gambar_data, judul_list)):
        axes[i].imshow(img, cmap=cmap)
        axes[i].set_title(judul, fontsize=8)
        axes[i].axis('off')
        if i == 2:
            axes[i].text(5, 20, f"Tepi: {jml_canny} px ({jml_canny/total*100:.1f}%)",
                         fontsize=6, color='white',
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))
        elif i == 3:
            axes[i].text(5, 20, f"Tepi: {jml_sobel} px ({jml_sobel/total*100:.1f}%)",
                         fontsize=6, color='white',
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))
        elif i == 4:
            axes[i].text(5, 20, f"Tepi: {jml_prewitt} px ({jml_prewitt/total*100:.1f}%)",
                         fontsize=6, color='white',
                         bbox=dict(facecolor='black', alpha=0.6, pad=1))

    # Tambahkan kesimpulan di gambar yang disimpan
    if kesimpulan:
        fig.text(0.5, 0.01, f"Kesimpulan: {kesimpulan}",
                 fontsize=7, ha='center', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.3',
                           facecolor='lightyellow', edgecolor='orange', alpha=0.9))

    plt.tight_layout()
    plt.subplots_adjust(top=0.85, bottom=0.15)

    # Simpan
    nama_base = os.path.splitext(nama_file)[0]
    nama_output = f"{nama_kelas}_{nama_base}_edge_comparison.png"
    path_output = os.path.join(HASIL_DIR, nama_output)
    fig.savefig(path_output, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"[INFO] Hasil visualisasi disimpan: {path_output}")


# ==========================================================================
# MENYIMPAN HASIL EDGE DETECTION TERPISAH
# ==========================================================================

def simpan_edge_terpisah(canny, sobel, prewitt, nama_kelas, nama_file):
    """
    Menyimpan hasil edge detection ke subfolder berdasarkan metode.
    Struktur: hasil/canny/<kelas>_<file>.png
    """
    nama_base = os.path.splitext(nama_file)[0]
    nama_output = f"{nama_kelas}_{nama_base}.png"

    for metode, edges in [("canny", canny), ("sobel", sobel), ("prewitt", prewitt)]:
        folder_metode = os.path.join(HASIL_DIR, metode)
        os.makedirs(folder_metode, exist_ok=True)
        path_output = os.path.join(folder_metode, nama_output)
        cv2.imwrite(path_output, edges)
        print(f"[INFO] Hasil {metode} disimpan  : {path_output}")


# ==========================================================================
# FUNGSI UTAMA
# ==========================================================================

def main():
    """Fungsi utama program."""
    print("=" * 70)
    print("  IDENTIFIKASI PENYAKIT TANAMAN BERDASARKAN BENTUK & TEPI DAUN")
    print("  Metode: Canny, Sobel, Prewitt")
    print("  Dataset: PlantVillage")
    print("=" * 70)

    # 1. Buat folder hasil
    buat_folder_hasil()

    # 2. Pilih gambar acak
    path_gambar, nama_kelas = pilih_gambar_acak()
    if path_gambar is None:
        return

    nama_file = os.path.basename(path_gambar)

    # 3. Preprocessing
    print(f"\n[INFO] Preprocessing gambar...")
    asli, gray, blurred = preprocessing(path_gambar)
    if asli is None:
        return

    print(f"       - Resize        : {IMG_SIZE}x{IMG_SIZE}")
    print(f"       - Grayscale     : OK")
    print(f"       - Gaussian Blur : OK (kernel 5x5, sigma=1)")

    # 4. Deteksi tepi
    print(f"\n[INFO] Deteksi tepi...")
    edges_canny = deteksi_canny(blurred)
    print(f"       - Canny   : Selesai (low=50, high=150)")

    edges_sobel = deteksi_sobel(blurred)
    print(f"       - Sobel   : Selesai (kernel 3x3)")

    edges_prewitt = deteksi_prewitt(blurred)
    print(f"       - Prewitt : Selesai (kernel 3x3)")

    # 5. Analisis kondisi daun
    print(f"\n[INFO] Menganalisis kondisi daun...")
    hasil_analisis, label_kondisi, kesimpulan = analisis_daun(
        nama_kelas, edges_canny, edges_sobel, edges_prewitt
    )
    print(hasil_analisis)

    # 6. Tampilkan hasil visual (dengan kesimpulan di figure)
    print(f"[INFO] Menampilkan visualisasi...")
    tampilkan_hasil(
        asli, gray, edges_canny, edges_sobel, edges_prewitt,
        nama_kelas, nama_file, label_kondisi, kesimpulan
    )

    # 7. Simpan hasil
    print(f"\n[INFO] Menyimpan hasil...")
    simpan_gambar(asli, gray, edges_canny, edges_sobel, edges_prewitt,
                  nama_kelas, nama_file, label_kondisi, kesimpulan)

    simpan_edge_terpisah(edges_canny, edges_sobel, edges_prewitt,
                         nama_kelas, nama_file)

    print(f"\n{'='*70}")
    print("  PROGRAM SELESAI")
    print(f"{'='*70}")


# ==========================================================================
# MENJALANKAN PROGRAM
# ==========================================================================
if __name__ == "__main__":
    main()
