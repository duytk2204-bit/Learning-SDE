"""List the overfull boxes of a LaTeX log with the file that was open at that point."""
import re
import sys

log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
TOKEN = re.compile(r"\((?:\./)?((?:sections|tables)/[^\s()]+)|(\))|Overfull \\hbox \(([0-9.]+)pt too wide\) in (?:paragraph|alignment) at lines (\d+)--(\d+)")
stack = []
for m in TOKEN.finditer(log):
    if m.group(1):
        stack.append(m.group(1))
    elif m.group(2):
        if stack:
            stack.pop()
    else:
        where = stack[-1] if stack else "main"
        print(f"{float(m.group(3)):7.1f}pt  {where}  lines {m.group(4)}-{m.group(5)}")
