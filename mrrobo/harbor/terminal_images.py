"""Render host camera snapshots in a reserved region of the curses screen."""

import base64
import fcntl
import os
import struct
import sys
import termios
import zlib

ESC = "\033"
ST = ESC + "\\"


def graphics():
    return os.getenv("TERM") == "xterm-kitty" and not os.getenv("TMUX")


def cell_size():
    try:
        rows, cols, width, height = struct.unpack(
            "HHHH", fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, bytes(8))
        )
        if rows and cols and width and height:
            return width / cols, height / rows
    except OSError:
        pass
    return 9, 18


def bitmap(image, ident, columns, rows):
    """Transmit RGB pixels in memory, with quiet replies to protect key input."""
    width, height = image.size
    data = base64.b64encode(zlib.compress(image.tobytes(), 1)).decode("ascii")
    params = f"a=T,f=24,o=z,s={width},v={height},i={ident},c={columns},r={rows},C=1,"
    for offset in range(0, len(data), 4096):
        more = int(offset + 4096 < len(data))
        yield f"{ESC}_G{params}q=2,m={more};{data[offset : offset + 4096]}{ST}"
        params = ""


def blocks(image, columns, rows):
    pixels = image.resize((columns, 2 * rows)).load()
    for y in range(rows):
        line = []
        for x in range(columns):
            r, g, b = pixels[x, 2 * y]
            u, v, w = pixels[x, 2 * y + 1]
            line.append(f"{ESC}[38;2;{r};{g};{b};48;2;{u};{v};{w}m▀")
        yield "".join(line) + ESC + "[0m"


class Previews:
    def __init__(self):
        self.regions = []

    def clear(self, screen):
        if not self.regions:
            return
        if graphics():
            for ident in self.regions:
                sys.stdout.write(f"{ESC}_Ga=d,d=I,i={ident},q=2;{ST}")
            sys.stdout.flush()
        # Curses doesn't know about the overlaid color blocks.
        screen.clearok(True)
        self.regions.clear()

    def draw(self, images, span, top, height):
        if not sys.stdout.isatty() or span < 3 or height < 1:
            return
        cw, ch = cell_size()
        output = [ESC + "7"]
        for index, image in enumerate(images):
            if image is None:
                continue
            frame = image.convert("RGB")
            frame.thumbnail((int((span - 1) * cw), int(height * ch)))
            cols = max(1, round(frame.width / cw))
            rows = max(1, round(frame.height / ch))
            x = 3 + index * span + (span - cols) // 2
            ident = 735100 + index
            self.regions.append(ident)
            if graphics():
                output.append(f"{ESC}[{top + 1};{x}H")
                output.extend(bitmap(frame, ident, cols, rows))
            else:
                for j, line in enumerate(blocks(frame, cols, rows)):
                    output.append(f"{ESC}[{top + 1 + j};{x}H{line}")
        output.append(ESC + "8")
        sys.stdout.write("".join(output))
        sys.stdout.flush()
