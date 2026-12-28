import sys

def hex_to_c_array(hex_file, c_file, c_type, name):
    with open(hex_file) as f:
        lines = [l.strip() for l in f if l.strip()]

    with open(c_file, "w") as out:
        out.write(f"#include <stdint.h>\n\n")
        out.write(f"const {c_type} {name}[{len(lines)}] = {{\n")
        for i, v in enumerate(lines):
            out.write(f"  0x{v},")
            if (i + 1) % 8 == 0:
                out.write("\n")
        out.write("\n};\n")

if __name__ == "__main__":
    hex_to_c_array(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
