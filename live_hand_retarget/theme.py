"""The studio's light theme: one palette for Tk widgets, ttk styles, previews and the 3D views."""

from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk


FONT = 'Segoe UI'
BG = '#f4f6f8'          # window
CARD = '#ffffff'        # panels
BORDER = '#dde2e8'
TEXT = '#1f2937'
MUTED = '#6b7480'
DISABLED = '#a7afb9'
ACCENT = '#0d8f72'      # live state, selection, primary buttons
ACCENT_HOVER = '#0b7a61'
ACCENT_SOFT = '#e3f3ee'
WARN = '#b26b00'        # timing notes (MANO age)
DANGER = '#d64545'      # record, stop, servo off
DANGER_HOVER = '#b93a3a'
HOVER = '#eef1f5'
PRESSED = '#e3e8ee'
VIEW = '#eef1f4'        # behind video, previews and the 3D views
VIEW_RGB = (238, 241, 244)
VIEW_BGR = VIEW_RGB[::-1]
VIEW_GL = tuple(channel / 255. for channel in VIEW_RGB)
SCENE_RGB = (251, 252, 253)   # behind the 3D views: a bright room
SCENE = '#%02x%02x%02x' % SCENE_RGB
SCENE_GL = tuple(channel / 255. for channel in SCENE_RGB)


def check_box(fill, border, mark=None, size=16, scale=4):
    """A rounded check box (with a check mark) and a margin before its label, antialiased."""
    big = size * scale
    image = Image.new('RGBA', (big + 6 * scale, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((scale, scale, big - scale, big - scale), radius=3 * scale, fill=fill,
                           outline=border, width=scale)
    if mark is not None:
        draw.line([(4.2 * scale, 8.4 * scale), (6.9 * scale, 11.1 * scale), (11.8 * scale, 5.4 * scale)],
                  fill=mark, width=round(2.1 * scale), joint='curve')
    return image.resize((size + 6, size), Image.Resampling.LANCZOS)


def check_indicator(style, root):
    """Replace clam's crossed box with a rounded box and a check mark in the accent colour."""
    if 'Light.Checkbutton.indicator' in style.element_names():
        return
    images = {key: ImageTk.PhotoImage(check_box(*colors), master=root) for key, colors in (
        ('off', (CARD, '#b6bfca')), ('on', (ACCENT, ACCENT, 'white')),
        ('disabled_off', (HOVER, BORDER)), ('disabled_on', (BORDER, BORDER, 'white')))}
    root.theme_images = images   # Tk keeps no reference of its own
    style.element_create('Light.Checkbutton.indicator', 'image', images['off'],
                         ('disabled', 'selected', images['disabled_on']), ('disabled', images['disabled_off']),
                         ('selected', images['on']), sticky='')
    for name in ('TCheckbutton', 'Card.TCheckbutton'):
        style.layout(name, [('Checkbutton.padding', {'sticky': 'nswe', 'children': [
            ('Light.Checkbutton.indicator', {'side': 'left', 'sticky': ''}),
            ('Checkbutton.focus', {'side': 'left', 'sticky': 'w', 'children': [
                ('Checkbutton.label', {'sticky': 'nswe'})]})]})])


def apply_theme(root):
    """Configure the ttk styles used by the studio and the DG-5F window."""
    style = ttk.Style(root)
    style.theme_use('clam')
    style.configure('.', background=BG, foreground=TEXT, font=(FONT, 10), bordercolor=BORDER,
                    lightcolor=BG, darkcolor=BG, troughcolor=HOVER, focuscolor=ACCENT,
                    selectbackground=ACCENT, selectforeground='white', fieldbackground=CARD, insertcolor=TEXT)
    for name, background in (('', BG), ('Card.', CARD)):
        style.configure(f'{name}TFrame', background=background)
        style.configure(f'{name}TLabel', background=background, foreground=TEXT)
        style.configure(f'{name}Muted.TLabel', background=background, foreground=MUTED, font=(FONT, 9))
        style.configure(f'{name}Heading.TLabel', background=background, foreground=TEXT, font=(FONT, 11, 'bold'))
        style.configure(f'{name}TCheckbutton', background=background, foreground=TEXT, padding=(2, 1))
        style.map(f'{name}TCheckbutton', background=[('active', background)], foreground=[('disabled', DISABLED)])
    check_indicator(style, root)
    style.configure('Title.TLabel', background=BG, foreground=TEXT, font=(FONT, 15, 'bold'))
    style.configure('Mono.Card.TLabel', background=CARD, foreground=TEXT, font=('Consolas', 9))
    style.configure('TSeparator', background=BORDER)

    style.configure('TButton', background=CARD, foreground=TEXT, bordercolor='#cdd4dc', lightcolor=CARD,
                    darkcolor=CARD, padding=(12, 5), focusthickness=0)
    style.map('TButton', background=[('disabled', BG), ('pressed', PRESSED), ('active', HOVER)],
              foreground=[('disabled', DISABLED)], lightcolor=[('pressed', PRESSED), ('active', HOVER)],
              darkcolor=[('pressed', PRESSED), ('active', HOVER)])
    for name, color, hover in (('Accent', ACCENT, ACCENT_HOVER), ('Danger', DANGER, DANGER_HOVER)):
        style.configure(f'{name}.TButton', background=color, foreground='white', bordercolor=color,
                        lightcolor=color, darkcolor=color, font=(FONT, 10, 'bold'))
        style.map(f'{name}.TButton', background=[('disabled', BORDER), ('active', hover)],
                  foreground=[('disabled', CARD)], bordercolor=[('disabled', BORDER), ('active', hover)],
                  lightcolor=[('disabled', BORDER), ('active', hover)],
                  darkcolor=[('disabled', BORDER), ('active', hover)])
    style.configure('Small.TButton', padding=(9, 2), font=(FONT, 9))

    for name, background in (('TNotebook', BG), ('Card.TNotebook', CARD)):
        style.configure(name, background=background, borderwidth=0, tabmargins=(0, 0, 0, 0))
        style.configure(f'{name}.Tab', background=background, foreground=MUTED, bordercolor=BORDER,
                        lightcolor=background, darkcolor=background, padding=(16, 6), font=(FONT, 10, 'bold'))
        style.map(f'{name}.Tab', background=[('selected', CARD if background == BG else ACCENT_SOFT)],
                  foreground=[('selected', ACCENT)],
                  lightcolor=[('selected', CARD if background == BG else ACCENT_SOFT)])

    style.configure('Card.TLabelframe', background=CARD, bordercolor=BORDER, lightcolor=CARD, darkcolor=CARD,
                    relief='solid', borderwidth=1)
    style.configure('Card.TLabelframe.Label', background=CARD, foreground=TEXT, font=(FONT, 10, 'bold'))
    for name in ('TEntry', 'TSpinbox'):
        style.configure(name, fieldbackground=CARD, background=CARD, bordercolor=BORDER, lightcolor=CARD,
                        darkcolor=CARD, arrowcolor=MUTED, padding=(5, 2))
        style.map(name, bordercolor=[('focus', ACCENT)], lightcolor=[('focus', CARD)])
    return style
