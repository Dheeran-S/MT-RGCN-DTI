import re
import os

with open("main.py", "r", encoding="utf-8") as f:
    code = f.read()

# Replace plt.savefig("fig...png", with plt.savefig(os.path.join(SAVE_DIR, "figures", "fig...png"),
def replacer(m):
    return 'plt.savefig(os.path.join(SAVE_DIR, "figures", ' + m.group(1) + '"' + m.group(2) + '")'

code = re.sub(r'plt\.savefig\(([f]?)"(fig[^"]+\.png)"', replacer, code)

with open("main.py", "w", encoding="utf-8") as f:
    f.write(code)

print("Patch applied")
