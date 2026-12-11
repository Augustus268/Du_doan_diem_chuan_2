import re
import requests
import pandas as pd
from bs4 import BeautifulSoup

URL = "https://diemthi.tuyensinh247.com/diem-chuan/dai-hoc-mo-dia-chat-MDA.html"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def crawl_diem_chuan_thpt(url: str) -> pd.DataFrame:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    # Duyệt thẻ và gộp text (xử lý được thẻ <span>/<strong> lồng bên trong)
    # Dùng ^ để không khớp nhầm nút "Xem thêm điểm chuẩn theo phương thức Điểm thi THPT..."
    heading = None
    heading_text = ""
    for tag in soup.find_all(["h2", "h3", "h4", "p", "div"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if len(text) < 120 and re.match(
            r"^Điểm chuẩn theo phương thức\s+Điểm thi THPT", text, re.I
        ):
            heading = tag
            heading_text = text
            break

    if not heading:
        raise ValueError("Không tìm thấy mục Điểm thi THPT trên trang.")

    print(f"Đã tìm thấy mục: {heading_text}")

    table = heading.find_next("table")
    if not table:
        raise ValueError("Không tìm thấy bảng dữ liệu phía dưới tiêu đề.")

    headers = [th.get_text(" ", strip=True) for th in table.find_all("th")]

    rows = []
    for tr in table.find_all("tr"):
        cols = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
        if not cols or any("Tuyensinh247.com" in c for c in cols):
            continue
        if len(cols) >= 3:
            rows.append(cols[: len(headers)] if headers else cols)

    return pd.DataFrame(rows, columns=headers if headers else None)


if __name__ == "__main__":
    df = crawl_diem_chuan_thpt(URL)
    print(f"Đã crawl thành công {len(df)} ngành.")
    print(df.head())

    df.to_csv("diem_chuan_humg_thpt.csv", index=False, encoding="utf-8-sig")
    df.to_excel("diem_chuan_humg_thpt.xlsx", index=False)