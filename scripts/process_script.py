def add_seperator(filepath: str) -> None:
    """
    Reads a .sh file, processes its content so that every line except the last one
    ends with a backslash (if not already present), and then writes the modified
    content back to the same file.

    Args:
        filepath (str): The path to the .sh file.
    """
    # Read the file's content and split into lines while stripping trailing whitespace
    with open(filepath, 'r', encoding='utf-8') as file:
        lines = [line.rstrip() for line in file.read().splitlines()]

    # Process each line: add "   \" to every line except the last one if not already present
    processed_lines = []
    for i, line in enumerate(lines):
        if i < len(lines) - 1:
            # Add the backslash if the line doesn't already end with one
            if not line.endswith("\\"):
                processed_lines.append(line + " \\")
            else:
                processed_lines.append(line)
        else:
            processed_lines.append(line)

    # Write the modified content back to the same file
    with open(filepath, 'w', encoding='utf-8') as file:
        file.write("\n".join(processed_lines))


if __name__ == '__main__':
    sh_file = 'pre_train_llama32.sh'
    add_seperator(sh_file)
