# Script presentasi dan persiapan demonstrasi — P01 Automatic Document Scanner

**Durasi target: 8 menit presentasi + 3–5 menit demonstrasi.** Sesuaikan pembagian pembicara dengan jumlah anggota. Ganti identitas kelompok/dosen sebelum pengumpulan. Angka berikut bersumber dari evaluasi aktual yang disimpan di folder `results/`.

## A. Script presentasi (8 menit)

### Slide 1 — Judul (00:00–00:40)
Selamat pagi/siang Bapak/Ibu dosen dan teman-teman. Kami dari kelompok [nomor kelompok] akan mempresentasikan proyek akhir Computer Vision yang berjudul Automatic Document Scanner. Tujuan proyek ini adalah membuat sistem yang dapat mengolah foto dokumen menjadi hasil scan dengan mendeteksi batas kertas, memperbaiki perspektif, dan meningkatkan kualitas citra. Sistem ini menggunakan pendekatan Computer Vision klasik berbasis OpenCV, sehingga tidak membutuhkan proses training model machine learning.

### Slide 2 — Permasalahan (00:40–01:20)
Ketika memotret dokumen, perspektif, bayangan, cahaya, dan latar dapat mengganggu hasil foto. Sistem mendeteksi empat sudut lalu memetakan dokumen menjadi persegi panjang dan menghasilkan scan. Pada 32 foto pengembangan, Ver3 memenuhi kriteria valid 32 foto dibanding notebook v5 milik tim yang valid pada 24 foto. Ini evaluasi geometri, bukan akurasi OCR atau generalisasi pada data baru.

### Slide 3 — Dataset (01:20–02:05)
Dataset terdiri atas 32 foto yang berasal dari pekerjaan tim sebelumnya. Variasi sudutnya meliputi 16 lurus, 8 miring, 5 ekstrem, dan 3 rotasi 90 derajat. Ada 19 foto berkondisi cahaya normal dan 13 cahaya rendah, dengan latar keramik serta kayu. Setiap foto memiliki ground truth empat titik sudut yang menjadi pembanding deteksi. Kami mengaudit delimiter, orientasi EXIF, posisi koordinat dan urutan sudut. Pada 27 baris, urutan koordinat diperbaiki menjadi siklik tanpa mengganti posisi anotasi aslinya. Dataset ini juga dipakai selama pengembangan parameter sehingga belum menjadi set uji independen.

### Slide 4 — Pipeline (02:05–03:00)
Foto di-resize untuk deteksi, kemudian grayscale dan filtering. Canny dan closing membantu menemukan batas. Ver3 menambahkan CLAHE, segmentasi Otsu pada luminance, komponen LAB a/b dan saturasi untuk menemukan kertas ketika bayangan mengganggu intensitas. Kandidat convex hull atau kontur empat titik dinilai berdasarkan luas, dukungan tepi setiap sisi, kontras lintas batas, dan penalti bingkai. Titik dikembalikan ke koordinat asli untuk homography. Output dapat berupa Adaptive, Global Otsu, grayscale, atau warna.

### Slide 5 — Desain evaluasi (03:00–03:50)
Lima konfigurasi diuji pada 32 foto yang sama: baseline, v5 teman, revisi kemarin, Ver3 Gaussian, dan Ver3 Median. V5 mempertahankan warp resize dan fallback aslinya; metode lain warp asli. Sukses valid apabila warp valid, IoU minimal 0,85 dan error sudut rata-rata maksimal tiga persen diagonal asli. Fallback tidak dihitung. Threshold dibandingkan pada ROI ground truth yang identik. Runtime median tiga kali per foto kemudian rata-rata.

### Slide 6 — Hasil deteksi (03:50–04:50)
Versi awal valid 22/32 atau 68,75 persen; v5 menghasilkan 27 kandidat tetapi 24 valid (75 persen); revisi kemarin valid 28/32 (87,50 persen). Ver3 Gaussian dan Median keduanya 32/32 valid (100 persen). Error Gaussian 5,19 px dan Median 6,29 px; Gaussian juga lebih cepat (sekitar 224 ms vs 358 ms). Pada 24 foto yang sama-sama valid, error v5 6,70 px dibanding Ver3 5,34 px. Ver3 menambah delapan kasus valid dibanding v5 tanpa kehilangan kasus. Runtime lebih tinggi karena lebih banyak jalur deteksi dan warp resolusi asli. Semua angka berlaku pada dataset pengembangan.

### Slide 7 — Thresholding (04:50–05:40)
Pada contoh foto cahaya rendah ini, global Otsu memilih satu ambang untuk seluruh ROI, sedangkan adaptive menghitung ambang berdasarkan lingkungan lokal piksel. Pada 13 foto cahaya rendah, rata-rata piksel hitam di margin turun dari 50,34 persen menjadi 3,76 persen. Pada 19 foto cahaya normal turun dari 22,01 persen menjadi 3,51 persen. Metrik ini menunjukkan lebih sedikit area margin yang menjadi hitam, sehingga merupakan indikator kebersihan latar; bukan bukti tingkat akurasi teks. Adaptive lebih lambat, tetapi bermanfaat untuk pencahayaan yang tidak merata.

### Slide 8 — Kasus sulit (05:40–06:40)
Pada revisi kemarin, raw3, raw6, raw7 dan raw13 gagal akibat bayangan atau batas lemah. Ver3 menemukan semua batas sesuai kriteria. Biru menunjukkan anotasi, hijau prediksi. Perbaikan menggunakan kontras warna dan dukungan setiap sisi, tanpa ground truth dalam detektor. Kami juga mencoba 16 dokumen sintetis dan 3 citra negatif dalam stress test eksplorasi; semua lulus setelah pengaman kontras rendah. Namun ini belum pengujian independen terhadap foto nyata baru.

### Slide 9 — Aplikasi dan kesimpulan (06:40–08:00)
Di aplikasi Gradio, pengguna bisa memilih scan satu foto, empat titik manual, atau batch ZIP. Pilihan filter, mode output, rotasi dan fallback terpisah membantu jika deteksi otomatis tidak sesuai. Kandidat otomatis tetap harus diperiksa. Batch menghasilkan ZIP dengan CSV status. Kesimpulannya, Ver3 valid 32/32 foto pengembangan dan Adaptive Threshold membantu kebersihan margin. Keterbatasannya ialah waktu proses lebih tinggi, dataset kecil, anotasi manual, belum ada OCR dan belum diuji pada foto nyata independen. Terima kasih.

## B. Demonstrasi langsung / rekaman (4 menit)

Sebelum demo:
1. Ekstrak ZIP, masuk ke direktori proyek, instal `python -m pip install -r requirements.txt`.
2. Jalankan `python src/main.py`, kemudian buka alamat localhost sesuai terminal. Jika memakai Colab, jalankan notebook setelah ZIP tersedia, ubah LAUNCH menjadi True; izin share hanya untuk foto yang aman dibagikan.
3. Siapkan foto raw23 untuk perbandingan threshold, raw7 dan raw13 untuk kasus sulit yang kini valid; foto kosong untuk contoh fallback. Jangan memakai foto yang memuat informasi pribadi tanpa izin.
4. Gunakan `demo/demo.mp4` sebagai video cadangan atau bahan rekaman; video tersebut adalah demonstrasi hasil eksperimen dengan caption, bukan rekaman UI live dan tidak memiliki narasi audio.

| Durasi | Aksi | Narasi singkat |
|---|---|---|
| 0:00–0:30 | Buka aplikasi, unggah raw23 | Ini adalah input foto berkondisi cahaya rendah. |
| 0:30–1:15 | Pilih Gaussian, Adaptive, rotasi 0; Scan document | Tahap grayscale, Canny, dan prediksi sudut ditampilkan. Periksa batas kertas dan hasil koreksi. |
| 1:15–2:00 | Ubah ke Global, proses kembali, bandingkan | Global memakai satu ambang; adaptive menggunakan lingkungan lokal sehingga lebih baik terhadap cahaya tidak merata pada contoh ini. |
| 2:00–2:30 | Coba rotasi 90/180, kembalikan 0, unduh PNG | Pengguna bisa menyesuaikan orientasi tulisan dan menyimpan hasil. |
| 2:30–3:15 | Unggah raw7/raw13, proses; lalu coba citra kosong | Ver3 memperbaiki kasus lama. Citra kosong dapat ditolak, dan pengguna bisa memilih fallback atau empat titik manual bila ada dokumen. |
| 3:15–4:00 | Tampilkan tabel hasil evaluasi di notebook | Dari 32 foto, Ver3 valid 32 dibanding v5 24 dengan kriteria sama. Jelaskan keterbatasan dataset dan akurasi OCR yang belum diukur. |

Catatan: kode callback Gradio telah dites langsung dengan input, keluaran dan unduhan PNG; antarmuka Blocks berhasil dibangun. Hosting/live browser Gradio belum diuji pada lingkungan pembuatan paket. Uji di perangkat/Colab sebelum merekam layar final.

## C. Persiapan tanya jawab

| Pertanyaan dosen | Jawaban |
|---|---|
| Mengapa menggunakan Computer Vision klasik? | Karena bentuk dokumen umumnya empat sudut, sehingga fitur tepi dan geometri bisa dimanfaatkan tanpa dataset pelatihan besar. Namun metode klasik rentan terhadap bayangan dan latar kompleks. |
| Apa perbedaan image processing dan Computer Vision dalam proyek ini? | Grayscale, blur dan threshold memperbaiki/mengubah citra. Deteksi objek dokumen dan interpretasi empat sudut merupakan tugas Computer Vision. |
| Mengapa resize, padahal output ingin tajam? | Resize hanya untuk mendeteksi dengan biaya lebih rendah. Titik dipetakan ke resolusi asli untuk warp sehingga tidak perlu memperkecil resolusi hasil. |
| Apa fungsi Gaussian vs Median? | Gaussian melakukan rata-rata berbobot di lingkungan piksel dan mengurangi noise umum. Median memilih nilai tengah dan efektif pada noise impulsif; hasil bergantung karakter noise. |
| Mengapa perlu Canny? | Canny menghitung tepi berdasarkan gradien dan dua ambang, membantu menemukan batas kertas. |
| Apa fungsi morphological closing? | Dilation diikuti erosion untuk menghubungkan celah kecil pada tepi sehingga kontur lebih mungkin tertutup. |
| Mengapa beberapa konfigurasi Canny? | Batas kertas memiliki kontras berbeda. Multi-threshold memperluas kandidat; skor dan validasi membantu memilih kandidat yang sesuai. Trade-off-nya waktu proses lebih tinggi. |
| Apa itu homography? | Matriks transformasi proyekif 3×3 yang memetakan empat titik input ke empat titik target sehingga foto perspektif dimodelkan sebagai persegi panjang planar. |
| Apa maksud IoU? | Luas irisan poligon prediksi dan ground truth dibagi luas gabungan; nilai 1 berarti tumpang tindih sempurna. |
| Apa mean corner error? | Rata-rata jarak Euclidean empat sudut setelah dicocokkan siklik dan reverse dengan ground truth. Menggunakan piksel resolusi asli; dinormalisasi terhadap diagonal untuk kriteria sukses. |
| Mengapa memilih 0,85 dan 3%? | Kriteria operasional untuk memeriksa ketepatan area dan posisi sudut secara bersamaan, ditetapkan untuk eksperimen ini. Bukan angka universal. |
| Mengapa bandingkan error pada sampel berpasangan? | V5 menemukan 27 kandidat; Ver3 32. Error semua kandidat tidak selalu memakai foto yang sama. Pada 24 foto yang valid keduanya, v5 6,70 px vs Ver3 5,34 px. |
| Apa beda global dan adaptive threshold? | Global memakai satu nilai threshold untuk citra/ROI, sedangkan adaptive menghitung threshold lokal dari lingkungan piksel. |
| Apakah margin hitam membuktikan teks terbaca? | Tidak. Metrik hanya proxy kebersihan margin. Keterbacaan perlu diuji dengan OCR/label karakter atau penilaian manusia yang terstruktur. |
| Apakah dataset ini data training dan testing terpisah? | Tidak ada training model. Tetapi 32 foto juga dipakai memilih parameter; hasil hanya evaluasi dataset pengembangan, belum estimasi performa generalisasi. |
| Apakah Ver3 pasti berhasil pada kondisi gelap? | Tidak. Semua foto pada dataset pengembangan valid, tetapi dataset kecil dan faktor kondisi bercampur. Foto baru bisa gagal. |
| Apa empat kasus sulit? | raw3, raw6, raw7 memiliki kandidat salah di revisi sebelumnya dan raw13 tidak memiliki kandidat. Ver3 berhasil pada empat foto ini, tetapi tidak menjamin semua foto baru. |
| Apa kontribusi revisi? | Audit label; deteksi multi-Canny, CLAHE, LAB/saturasi, ranking kontras antarsisi; warp asli; validasi, stress test, Gradio single/manual/batch, dokumentasi dan demo. |
| Apakah bisa memindai banyak halaman, OCR, atau auto-rotate? | Batch ZIP tersedia untuk banyak foto (satu dokumen planar per foto), output PNG/ZIP dan rotasi manual; OCR/auto-rotate belum ada. |
| Bagaimana memperbaiki versi berikutnya? | Tambah sampel independen, variasi pencahayaan dan latar, anotasi oleh beberapa orang, deteksi orientasi, teknik penanganan bayangan, dan evaluasi OCR/keterbacaan. |

## D. Checklist sebelum pengumpulan

- [ ] Isi nomor kelompok, identitas anggota/NIM dan dosen pada laporan, notebook, README dan slide jika diperlukan.
- [ ] Pastikan seluruh anggota dapat menjelaskan algoritma dan metrik.
- [ ] Jalankan eksperimen ulang bila mengubah parameter/data; konsistenkan angka laporan dan slide.
- [ ] Uji Gradio secara live pada perangkat dan siapkan foto demo yang aman.
- [ ] Rekam layar + narasi anggota jika dosen menghendaki video live/bernarasi.
- [ ] Setelah diundang sebagai collaborator, unggah perubahan melalui branch dan pull request, bukan menimpa repository asli tanpa konfirmasi.
