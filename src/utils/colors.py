def format_text(
    text,
    color=None,
    bg_color=None,
    bold=False,
    underline=False,
    blink=False,
    reverse=False,
    italic=False,
):
    """
    Format text with ANSI color codes and styling options.

    Args:
        text (str): The text to format
        color (str): Foreground color name or 256-color code
        bg_color (str): Background color name or 256-color code
        bold (bool): Bold text
        underline (bool): Underlined text
        blink (bool): Blinking text (not widely supported)
        reverse (bool): Reverse foreground/background
        italic (bool): Italic text

    Returns:
        str: Formatted text with ANSI codes

    Color options:
        Basic 8 colors: black, red, green, yellow, blue, magenta, cyan, white
        256 colors: Use number 0-255
        RGB: Tuple (r, g, b) where each value is 0-255
    """
    # Reset all attributes
    reset = "\033[0m"
    codes = []

    # Text attributes
    if bold:
        codes.append("1")  # Bold/bright
    if underline:
        codes.append("4")
    if blink:
        codes.append("5")
    if reverse:
        codes.append("7")
    if italic:
        codes.append("3")

    # Foreground color
    if color is not None:
        if isinstance(color, tuple) and len(color) == 3:
            # RGB color
            codes.append(f"38;2;{color[0]};{color[1]};{color[2]}")
        elif isinstance(color, int) and 0 <= color <= 255:
            # 256-color mode
            codes.append(f"38;5;{color}")
        elif isinstance(color, str):
            # Named colors
            color = color.lower()
            colors = {
                "black": "30",
                "red": "31",
                "green": "32",
                "yellow": "33",
                "blue": "34",
                "magenta": "35",
                "cyan": "36",
                "white": "37",
                "bright_black": "90",
                "bright_red": "91",
                "bright_green": "92",
                "bright_yellow": "93",
                "bright_blue": "94",
                "bright_magenta": "95",
                "bright_cyan": "96",
                "bright_white": "97",
            }
            if color in colors:
                codes.append(colors[color])

    # Background color
    if bg_color is not None:
        if isinstance(bg_color, tuple) and len(bg_color) == 3:
            # RGB color
            codes.append(f"48;2;{bg_color[0]};{bg_color[1]};{bg_color[2]}")
        elif isinstance(bg_color, int) and 0 <= bg_color <= 255:
            # 256-color mode
            codes.append(f"48;5;{bg_color}")
        elif isinstance(bg_color, str):
            # Named colors
            bg_color = bg_color.lower()
            bg_colors = {
                "black": "40",
                "red": "41",
                "green": "42",
                "yellow": "43",
                "blue": "44",
                "magenta": "45",
                "cyan": "46",
                "white": "47",
                "bright_black": "100",
                "bright_red": "101",
                "bright_green": "102",
                "bright_yellow": "103",
                "bright_blue": "104",
                "bright_magenta": "105",
                "bright_cyan": "106",
                "bright_white": "107",
            }
            if bg_color in bg_colors:
                codes.append(bg_colors[bg_color])

    # Build the ANSI code string
    if codes:
        ansi_code = "\033[" + ";".join(codes) + "m"
        return f"{ansi_code}{text}{reset}"
    else:
        return text


# Example usage
if __name__ == "__main__":
    # Basic colors
    print(format_text("Hello World!", color="red", bg_color="yellow", bold=True))

    # 256 colors
    print(format_text("256 colors", color=201, bg_color=232))

    # RGB colors
    print(format_text("RGB colors", color=(255, 128, 0), bg_color=(0, 64, 128)))

    # Multiple attributes
    print(
        format_text(
            "Blinking underlined text",
            color="bright_white",
            bg_color="red",
            blink=True,
            underline=True,
        )
    )

    # Italic and reversed
    print(format_text("Italic reversed", color="green", italic=True, reverse=True))
