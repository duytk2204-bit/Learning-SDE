"""Compare every displayed table cell to the archived run at reporting precision."""
import csv
import re
import sys
from pathlib import Path
from itertools import zip_longest

out = Path(sys.argv[1])
ref = Path("results-paper/tables")
numeric = re.compile(r"^[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?%?$")
def number(x):
    if numeric.fullmatch(x):
        return float(x.rstrip("%").replace(".","").replace(",","."))
    return None

def read(p):
    with p.open(encoding="utf-8-sig",newline="") as fp:
        return list(csv.reader(fp,delimiter=";"))

def compare():
    if out.resolve()==ref.parent.resolve():
        raise ValueError("Cannot compare an archive with itself")
    diff = missing = total = 0
    with (out/"verification.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f,delimiter=";")
        writer.writerow(["Bảng","Dòng CSV","Cột","Nhãn dòng","Lưu trữ","Kết quả","Chênh lệch","Trạng thái"])
        files=list(ref.glob("*.csv"))
        if len(files)!=70:
            raise ValueError("Missing reference tables")
        for path in sorted(files,key=lambda p:tuple(map(int,p.stem.split(".")))):
            a,b=read(path),read(out/"tables"/path.name)
            for i,(old,new) in enumerate(zip_longest(a,b,fillvalue=[]),1):
                for j,(x,y) in enumerate(zip_longest(old,new,fillvalue=""),1):
                    if not x and not y:
                        continue
                    total+=1
                    u,v=number(x),number(y)
                    delta="" if u is None or v is None else f"{v-u:.9g}"
                    status="khớp" if x==y else "khác"
                    if x!=y:
                        diff+=1
                        if (x and x!="--") and y in ("","--"):
                            missing+=1
                            status="thiếu"
                    writer.writerow([path.stem,i,j," · ".join(old[:2]),x,y,delta,status])
    print(f"{total} ô, {diff} khác, trong đó {missing} thiếu. Xem {out}/verification.csv")
    if missing:
        raise SystemExit("Missing results detected")
if __name__=="__main__":
    compare()
