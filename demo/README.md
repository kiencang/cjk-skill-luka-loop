# Thư mục demo

Các tệp trong thư mục này dùng để **kiểm thử nhanh và minh họa cách `cjk-skill-luka-loop` dịch tài liệu Trung – Nhật – Hàn (CJK) sang tiếng Việt mà vẫn giữ bố cục, hình ảnh, bảng biểu và công thức toán học**.

**Nội dung do AI tạo ra để làm mẫu thử.** Toàn bộ văn bản, bố cục, hình minh họa và biểu đồ trong ba tài liệu gốc tiếng Trung, tiếng Nhật và tiếng Hàn tại đây đều được tạo mới để làm mẫu kiểm thử — không phải bài báo hay chương sách đã xuất bản. Các số liệu, công thức và tài liệu tham khảo được đối chiếu theo các nghiên cứu khoa học công bố thực tế, tuy nhiên tài liệu mẫu này **chỉ dùng để thử nghiệm và minh họa kỹ thuật**, không dùng để trích dẫn hay thay thế nguồn học thuật gốc.

## Các tệp

| Ngôn ngữ | Chủ đề | Bản gốc (HTML & PDF 1 trang) | Bản dịch tiếng Việt | Ảnh so sánh |
|---|---|---|---|---|
| Tiếng Trung (giản thể) | Nghịch lý tiến hóa của gấu trúc khổng lồ | `zh_giant_panda_paradox.pdf`, `zh_giant_panda_paradox.html` | `giai_ma_nghich_ly_gau_truc_khong_lo.html` | `demo-zh-1.png` |
| Tiếng Nhật | Mô phỏng sinh học trên tàu Shinkansen & chim bói cá | `ja_shinkansen_kingfisher.pdf`, `ja_shinkansen_kingfisher.html` | `mo_phong_sinh_hoc_tau_shinkansen.html` | `demo-ja.png` |
| Tiếng Hàn | Khoa học vi sinh trong hũ sành Onggi lên men kim chi | `ko_onggi_kimchi_fermentation.pdf`, `ko_onggi_kimchi_fermentation.html` | `khoa_hoc_vi_sinh_hu_sanh_onggi.html` | `demo-ko.png` |

Các bản dịch tiếng Việt được tạo bằng `cjk-skill-luka-loop` v0.3.7 (chế độ bộ dự phòng `Compat` như trên Gemini Task, sử dụng model Gemini Neon ở mức suy luận cao — `High`). Bạn có thể tải trực tiếp các tệp `.pdf` lên Gemini Task để tự thử nghiệm, hoặc mở các tệp `.html` bằng trình duyệt để đối chiếu trực tiếp với bản gốc.

Thư mục này đã được loại trừ trong `.gitattributes` và **không nằm trong gói `cjk-skill-luka-loop.zip`** mà người dùng tải về.
