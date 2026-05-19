#!/usr/bin/env python3
"""
Latvian Hate Speech Labeling Tool
Fullscreen terminal tool for labeling comments.

Controls:
  j = neutral (0)
  k = offensive (1)
  l = hate speech (2)
  s = skip (move to next without labeling)
  r = remove entry (deletes row from dataset)
  u = undo last action
  q = save & quit

Usage:
  python3 labeler.py
  python3 labeler.py path/to/file.csv
"""

import curses
import csv
import sys
import os
import textwrap
import time

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lv_flagged_for_labeling.csv")

LABEL_MAP = {
    ord('j'): ('0', 'neutral'),
    ord('k'): ('1', 'offensive'),
    ord('l'): ('2', 'hate speech'),
}

LABEL_NAMES = {'0': 'neutral', '1': 'offensive', '2': 'hate speech', 'skip': 'skipped', '': 'unlabeled'}
LABEL_COLORS = {'0': 3, '1': 4, '2': 5, 'skip': 2, '': 2}  # curses color pair indices


def load_csv(filepath):
    csv.field_size_limit(sys.maxsize)
    rows = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            rows.append(row)
    return header, rows


def save_csv(filepath, header, rows):
    tmp = filepath + '.tmp'
    with open(tmp, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    os.replace(tmp, filepath)


def find_next_unlabeled(rows, start=0):
    for i in range(start, len(rows)):
        if rows[i][4].strip() in ('', 'skip'):
            return i
    return None


def find_prev_unlabeled(rows, current):
    """Find the most recently labeled row before current (for undo)."""
    for i in range(current - 1, -1, -1):
        if rows[i][4].strip() != '':
            return i
    return None


def count_labels(rows, removed_count=0):
    counts = {'0': 0, '1': 0, '2': 0, 'skip': 0, '': 0, 'removed': removed_count}
    for row in rows:
        label = row[4].strip()
        counts[label] = counts.get(label, 0) + 1
    return counts


def draw_screen(stdscr, rows, idx, last_save_count, message=None):
    stdscr.clear()
    height, width = stdscr.getmaxyx()

    if not rows:
        empty_msg = "No entries remaining."
        stdscr.addnstr(height // 2, max(0, (width - len(empty_msg)) // 2), empty_msg, width - 1)
        stdscr.refresh()
        return

    row = rows[idx]
    text = row[1]
    year = row[2]
    flag = row[3]
    label = row[4].strip()
    counts = count_labels(rows)
    total_labeled = counts['0'] + counts['1'] + counts['2']

    # --- Header bar ---
    header_text = f" LABELER  |  Comment {idx + 1} / {len(rows)}  |  Year: {year}  |  Flagged: {'yes' if flag == '1' else 'no'} "
    header_text = header_text.ljust(width - 1)
    stdscr.attron(curses.color_pair(1))
    stdscr.addnstr(0, 0, header_text, width - 1)
    stdscr.attroff(curses.color_pair(1))

    # --- Stats bar ---
    stats = f" Labeled: {total_labeled}  |  Neutral: {counts['0']}  Offensive: {counts['1']}  Hate: {counts['2']}  Skipped: {counts['skip']}  |  Remaining: {counts['']} "
    stats = stats.ljust(width - 1)
    stdscr.attron(curses.color_pair(6))
    stdscr.addnstr(1, 0, stats, width - 1)
    stdscr.attroff(curses.color_pair(6))

    # --- Comment text area ---
    text_start = 3
    text_end = height - 4
    available_lines = text_end - text_start
    available_width = width - 4  # 2 char padding each side

    # Wrap text
    wrapped_lines = []
    paragraphs = text.split('\n')
    for para in paragraphs:
        if para.strip() == '':
            wrapped_lines.append('')
        else:
            wrapped = textwrap.wrap(para, width=available_width)
            wrapped_lines.extend(wrapped if wrapped else [''])

    # Display text with scrolling indicator if needed
    for i, line in enumerate(wrapped_lines[:available_lines]):
        try:
            stdscr.addnstr(text_start + i, 2, line, available_width)
        except curses.error:
            pass

    if len(wrapped_lines) > available_lines:
        overflow_msg = f"  ... ({len(wrapped_lines) - available_lines} more lines) ..."
        try:
            stdscr.attron(curses.A_DIM)
            stdscr.addnstr(text_end, 2, overflow_msg, available_width)
            stdscr.attroff(curses.A_DIM)
        except curses.error:
            pass

    # --- Current label ---
    if label:
        label_display = f" Current label: {LABEL_NAMES.get(label, label)} ({label}) "
        color = LABEL_COLORS.get(label, 2)
        try:
            stdscr.attron(curses.color_pair(color))
            stdscr.addnstr(height - 3, 2, label_display, width - 4)
            stdscr.attroff(curses.color_pair(color))
        except curses.error:
            pass

    # --- Message line ---
    if message:
        try:
            stdscr.attron(curses.color_pair(7))
            stdscr.addnstr(height - 3, width // 2, f" {message} ", width // 2 - 2)
            stdscr.attroff(curses.color_pair(7))
        except curses.error:
            pass

    # --- Controls bar ---
    controls = "  j = neutral (0)    k = offensive (1)    l = hate speech (2)    s = skip    r = remove    u = undo    q = save & quit  "
    controls = controls.center(width - 1)
    try:
        stdscr.attron(curses.color_pair(1))
        stdscr.addnstr(height - 1, 0, controls, width - 1)
        stdscr.attroff(curses.color_pair(1))
    except curses.error:
        pass

    stdscr.refresh()


def main(stdscr, filepath):
    # Setup colors
    curses.start_color()
    curses.use_default_colors()
    curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_WHITE)   # header/footer
    curses.init_pair(2, curses.COLOR_YELLOW, -1)                  # unlabeled / skipped
    curses.init_pair(3, curses.COLOR_GREEN, -1)                   # neutral
    curses.init_pair(4, curses.COLOR_YELLOW, -1)                  # offensive
    curses.init_pair(5, curses.COLOR_RED, -1)                     # hate speech
    curses.init_pair(6, curses.COLOR_WHITE, curses.COLOR_BLUE)    # stats bar
    curses.init_pair(7, curses.COLOR_GREEN, -1)                   # messages
    curses.curs_set(0)
    stdscr.timeout(-1)

    # Load data
    header, rows = load_csv(filepath)

    # Find first unlabeled
    idx = find_next_unlabeled(rows, 0)
    if idx is None:
        stdscr.addstr(0, 0, "All comments are labeled! Nothing to do.")
        stdscr.refresh()
        stdscr.getch()
        return

    counts = count_labels(rows)
    total_labeled = counts['0'] + counts['1'] + counts['2']
    save_count = total_labeled
    last_save_count = save_count
    message = None
    undo_stack = []

    draw_screen(stdscr, rows, idx, last_save_count, message)

    while True:
        key = stdscr.getch()
        message = None

        if key == ord('q'):
            save_csv(filepath, header, rows)
            draw_screen(stdscr, rows, idx, last_save_count, "Saving and quitting...")
            break

        elif key in LABEL_MAP:
            label_val, label_name = LABEL_MAP[key]
            undo_stack.append((idx, rows[idx][4]))
            rows[idx][4] = label_val
            save_count += 1

            # Auto-save every 10 labels
            if save_count % 10 == 0:
                save_csv(filepath, header, rows)
                last_save_count = save_count
                message = "Auto-saved"

            # Move to next unlabeled
            next_idx = find_next_unlabeled(rows, idx + 1)
            if next_idx is None:
                next_idx = find_next_unlabeled(rows, 0)
            if next_idx is None:
                save_csv(filepath, header, rows)
                draw_screen(stdscr, rows, idx, last_save_count, "All done! All comments labeled. Saved.")
                stdscr.getch()
                break
            idx = next_idx

        elif key == ord('s'):
            undo_stack.append((idx, rows[idx][4]))
            rows[idx][4] = 'skip'

            next_idx = find_next_unlabeled(rows, idx + 1)
            if next_idx is None:
                next_idx = find_next_unlabeled(rows, 0)
            if next_idx is None:
                save_csv(filepath, header, rows)
                draw_screen(stdscr, rows, idx, last_save_count, "All done! Saved.")
                stdscr.getch()
                break

            idx = next_idx
            message = "Skipped"

        elif key == ord('r'):
            undo_stack.append(('remove', idx, rows[idx][:]))
            del rows[idx]

            if not rows:
                save_csv(filepath, header, rows)
                draw_screen(stdscr, rows, 0, last_save_count, "All entries removed. Saved.")
                stdscr.getch()
                break

            if idx >= len(rows):
                idx = len(rows) - 1

            message = "Removed entry"

        elif key == ord('u'):
            if undo_stack:
                action = undo_stack.pop()

                if action[0] == 'remove':
                    _, restore_idx, row_data = action
                    rows.insert(restore_idx, row_data)
                    idx = restore_idx
                    message = "Restored removed entry"
                else:
                    prev_idx, prev_label = action
                    current_label = rows[prev_idx][4]

                    if current_label in ('0', '1', '2') and prev_label not in ('0', '1', '2'):
                        save_count -= 1
                    elif current_label not in ('0', '1', '2') and prev_label in ('0', '1', '2'):
                        save_count += 1

                    rows[prev_idx][4] = prev_label
                    idx = prev_idx
                    message = "Undone"
            else:
                message = "Nothing to undo"

        elif key == curses.KEY_RESIZE:
            pass  # just redraw

        draw_screen(stdscr, rows, idx, last_save_count, message)


if __name__ == '__main__':
    filepath = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_FILE
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        sys.exit(1)
    print(f"Loading {filepath}...")
    curses.wrapper(lambda stdscr: main(stdscr, filepath))
    print("Done. Labels saved.")
