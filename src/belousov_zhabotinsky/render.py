#!/usr/bin/python

import argparse
import curses
import time

import numpy as np

from .functions import (
    RNG,
    add_perturbation,
    init_grid,
    update_bz,
    update_ch,
    update_fn,
    update_gs,
    variable_coefficients,
)


def parse_args():

    COEFFICIENTS = (1.0, 1.0, 1.0)
    COLORS = RNG.choice(6, 10) + 1  # valid range is 1-7
    ASCIIS = [" .:?!@~¨*&+"[x] for x in RNG.choice(10, 10)]

    # ASCIIS = (" ", ".", " ", ":", "*", "*", "#", "#", "@", "@")
    # COLORS = (1, 1, 2, 2, 2, 3, 3, 3, 7, 1)

    # COLORS = (1, 2, 3, 4, 1, 2, 3, 4, 1, 2)
    # ASCIIS = list(map(str, range(10)))

    parser = argparse.ArgumentParser(
        prog="belousov-zhabotinsky",
        description="""The python package you never knew you needed! Now you
        can appreciate all the glory of the Belousov-Zhabotinsky reaction from
        the comfort of your console window with a state of the art ASCII art
        rendering. Your life will never be the same!""",
        epilog="""You can exit
        the program by pressing any key, but using the Ctrl key can cause the
        terminal to bug. For bug report or more information:
        https://github.com/neumann-mlucas/belousov-zhabotinsky""",
    )
    parser.add_argument(
        "-a",
        "--asciis",
        action="store",
        default=ASCIIS,
        nargs=10,
        help="""10 ASCII characters to be use in the rendering. Each point in
        the screen has a value between 0 and 1, and each ASCII character used
        as an input represents a range of values (e.g. 0.0-0.1, 0.1-0.2 etc)""",
    )
    parser.add_argument(
        "-b",
        "--background",
        action="store",
        default=0,
        type=int,
        help="""Background color [int 0-7]. 0:black, 1:red, 2:green, 3:yellow,
        4:blue, 5:magenta, 6:cyan, and 7:white""",
    )
    parser.add_argument(
        "-c",
        "--colors",
        action="store",
        default=COLORS,
        nargs=10,
        type=int,
        help="""10 numbers in the [0-7] range for mapping colors to the ASCII
        characters. 0:black, 1:red, 2:green, 3:yellow, 4:blue, 5:magenta,
        6:cyan, and 7:white""",
    )
    parser.add_argument(
        "-coef",
        "--coefficients",
        action="store",
        default=COEFFICIENTS,
        nargs=3,
        type=float,
        help="""Values for alpha, beta and gamma -- changes the reaction's
        behavior. Default is alpha=1.0, beta=1.0, gamma=1.0""",
    )
    parser.add_argument(
        "-s",
        "--symmetry",
        action="store",
        default=1,
        type=int,
        help="""Symmetric mode, generates a n-fold symmetric grid""",
    )
    parser.add_argument(
        "-ch",
        "--cahn-hillard",
        action="store_true",
        default=False,
        help="""Use the Cahn-Hillard equations""",
    )
    parser.add_argument(
        "-gs",
        "--gray-scott",
        action="store_true",
        default=False,
        help="""Use the Gray-Scott equations""",
    )
    parser.add_argument(
        "-p",
        "--add-perturbation",
        action="store_true",
        default=False,
        help="""Add a perturbation to the uncial grid""",
    )
    parser.add_argument(
        "-fn",
        "--fitzhugh-nagumo",
        action="store_true",
        default=False,
        help="""Use the FitzHugh-Nagumo equations (Turing patterns)""",
    )
    parser.add_argument(
        "-vc",
        "--variable-coefficients",
        action="store_true",
        default=False,
        help="""Make coefficients variable within the grid [TESTING]""",
    )
    args = parser.parse_args()

    # I NEED TO THINK IN A BETTER WAY OF DOING THIS
    if args.fitzhugh_nagumo:
        args.update_grid = update_fn
        args.dim = 2
        args.step_size = 10
        if args.coefficients == COEFFICIENTS:
            args.coefficients = (-0.005, 10)
    elif args.cahn_hillard:
        args.update_grid = update_ch
        args.dim = 1
        args.step_size = 50
        if args.coefficients == COEFFICIENTS:
            args.coefficients = (0.05,)
    elif args.gray_scott:
        args.update_grid = update_gs
        args.dim = 2
        args.step_size = 50
        args.add_perturbation = True
        if args.coefficients == COEFFICIENTS:
            args.coefficients = (0.0374, 0.0584)
    else:
        args.update_grid = update_bz
        args.dim = 3
        args.step_size = 1

    args.coefficients = args.coefficients[: args.dim]

    return args


# Target frame time; the key poll waits only for what the frame left over.
FRAME_MS = 25
# Simulation share of a frame. The rest is left for drawing, so the frame rate
# stays steady and a slow machine runs the simulation slower instead.
SIM_BUDGET_S = 0.015


def char_indices(grid):
    """Map species A to an index into the 10 ASCII / color slots.

    Truncates toward zero like int(). Negative values (Cahn-Hilliard runs in
    [-1, 1]) wrap the way a negative list index does."""
    return np.trunc(grid[0] * 10).astype(int) % 10


def init_screen(args):
    """Set ncurses screen and returns the screen object"""

    screen = curses.initscr()
    curses.curs_set(0)

    curses.start_color()
    curses.init_pair(1, 1, args.background)
    curses.init_pair(2, 2, args.background)
    curses.init_pair(3, 3, args.background)
    curses.init_pair(4, 4, args.background)
    curses.init_pair(5, 5, args.background)
    curses.init_pair(6, 6, args.background)
    curses.init_pair(7, 7, args.background)

    screen.clear()

    return screen


def render(args):
    """Initializes grid then update and render it ad infinitum"""

    # Local variables are faster than objects attributes
    asciis = args.asciis
    colors = args.colors
    coefficients = args.coefficients
    step_size = args.step_size
    update_grid = args.update_grid

    # Initialize screen and grid
    screen = init_screen(args)
    height, width = screen.getmaxyx()
    size = (args.dim, height, width)
    grid = init_grid(size, args.symmetry)

    if args.variable_coefficients:
        coefficients = variable_coefficients(coefficients, size)
    if args.add_perturbation:
        grid = add_perturbation(grid, size)

    attrs = [curses.color_pair(c) | curses.A_BOLD for c in colors]
    shown = np.full((height, width), -1)  # char index on screen per cell

    while True:
        frame_start = time.perf_counter()

        # Update grid: up to step_size steps (some equations are 'slower' than
        # others), stopping early when the frame's simulation budget is spent
        for _ in range(step_size):
            grid = update_grid(grid, size, coefficients)
            if time.perf_counter() - frame_start > SIM_BUDGET_S:
                break

        # Redraw only the cells whose character changed since the last frame
        idx = char_indices(grid)
        changed = idx != shown
        changed[-1, -1] = False  # addstr on the bottom-right cell raises
        for line, column in zip(*np.nonzero(changed), strict=True):
            k = idx[line, column]
            screen.addstr(int(line), int(column), asciis[k], attrs[k])
        shown = idx

        screen.refresh()

        # Any key ends rendering. getch() doubles as the frame limiter: it waits
        # out the rest of FRAME_MS, or returns at once when the frame ran long.
        elapsed_ms = (time.perf_counter() - frame_start) * 1000
        screen.timeout(max(0, round(FRAME_MS - elapsed_ms)))
        if screen.getch() != -1:
            curses.endwin()
            break


def main():
    args = parse_args()
    render(args)


if __name__ == "__main__":
    main()
