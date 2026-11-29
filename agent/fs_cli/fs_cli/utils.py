class Colors:
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    BOLD = '\033[1m'
    END = '\033[0m'


def success(msg: str):
    """打印成功消息"""
    print(f"{Colors.GREEN}✓{Colors.END} {msg}")


def error(msg: str):
    """打印错误消息"""
    print(f"{Colors.YELLOW}✗{Colors.END} {msg}")


def info(msg: str):
    """打印信息消息"""
    print(f"{Colors.CYAN}ℹ{Colors.END} {msg}")


def format_table(headers: list, rows: list, widths: list = None):
    """格式化表格输出"""
    if not rows:
        return

    if widths is None:
        widths = [len(h) for h in headers]
        for row in rows:
            for i, cell in enumerate(row):
                widths[i] = max(widths[i], len(str(cell)))

    header_row = "  ".join(h.ljust(w) for h, w in zip(headers, widths))
    print(f"{Colors.BOLD}{header_row}{Colors.END}")
    print("-" * (sum(widths) + 2 * (len(widths) - 1)))

    for row in rows:
        print("  ".join(str(cell).ljust(w) for cell, w in zip(row, widths)))