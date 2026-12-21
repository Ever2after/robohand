"""Physical DG-5F-M control window for Live Capture: left and right hand."""

import tkinter as tk
from tkinter import ttk

from .dg5f_follow import DURATION_MS, FOLLOW_GAINS, Follower, RATE_HZ
from .dg5f_io import FACTORY_GAINS, Gains
from .theme import BG, BORDER, CARD


FINGER_NAMES = ('엄지', '검지', '중지', '약지', '소지')
SIDES = ('left', 'right')


class HandSection(tk.Frame):
    """Status and joint table of one hand, with its own on/off switch, on a bordered card."""

    def __init__(self, parent, follower, on_toggle):
        super().__init__(parent, bg=CARD, highlightthickness=1, highlightbackground=BORDER, highlightcolor=BORDER)
        self.follower = follower
        self.enabled = tk.BooleanVar(self, True)
        body = ttk.Frame(self, style='Card.TFrame', padding=(12, 10, 12, 10))
        body.pack(fill='both', expand=True)
        header = ttk.Frame(body, style='Card.TFrame')
        header.grid(row=0, column=0, columnspan=4, sticky='ew')
        ttk.Checkbutton(header, text=f'{follower.name} 사용', variable=self.enabled, style='Card.TCheckbutton',
                        command=lambda: on_toggle(self)).pack(side='left')
        ttk.Label(header, text=f'{follower.host}:502 · {follower.name} 추적 → 리타겟 20축 → 실기',
                  style='Card.Muted.TLabel').pack(side='left', padx=(10, 0))
        self.input = tk.StringVar(self)
        self.status = tk.StringVar(self)
        ttk.Label(body, textvariable=self.input, style='Card.TLabel').grid(
            row=1, column=0, columnspan=4, sticky='w', pady=(6, 0))
        ttk.Label(body, textvariable=self.status, wraplength=600, justify='left', style='Card.Muted.TLabel').grid(
            row=2, column=0, columnspan=4, sticky='w', pady=(2, 8))
        ttk.Label(body, text='관절 1→4 (°)', style='Card.Muted.TLabel').grid(row=3, column=0, pady=2)
        for column, title in enumerate(('리타겟 목표', '전송', '실측'), start=1):
            ttk.Label(body, text=title, style='Card.Muted.TLabel').grid(row=3, column=column, pady=2)
        self.cells = []
        for row, name in enumerate(FINGER_NAMES, start=4):
            ttk.Label(body, text=name, style='Card.TLabel').grid(row=row, column=0, padx=(0, 6))
            labels = []
            for column in range(1, 4):
                label = ttk.Label(body, text='—', style='Mono.Card.TLabel', width=24, anchor='center')
                label.grid(row=row, column=column, padx=3, pady=1)
                labels.append(label)
            self.cells.append(labels)

    def refresh(self, state):
        enabled = self.enabled.get()
        current = '' if state['total_ma'] is None else f' · 전류 합 {state["total_ma"]} mA'
        self.status.set(state['status'] + (f' · 전송 {state["count"]}회' if state['following'] else '') + current)
        name = state['name']
        self.input.set({'live': f'{name} 리타겟 입력 수신 중',
                        'acquiring': f'{name} 감지됨 · 안정될 때까지 대기',
                        'none': f'{name} 입력 없음 · 마지막 목표 유지'}[state['input']]
                       + ('' if enabled else ' · 사용 안 함'))
        for column, key in enumerate(('target', 'sent', 'feedback')):
            values = state[key]
            for finger, labels in enumerate(self.cells):
                text = '—' if values is None else ' '.join(f'{v:5.1f}' for v in values[finger * 4:finger * 4 + 4])
                if labels[column].cget('text') != text:
                    labels[column].configure(text=text)


class DG5FPanel(tk.Toplevel):
    def __init__(self, parent, followers=None):
        super().__init__(parent, bg=BG)
        self.title('Tesollo DG-5F-M | 실기 제어 (양손)')
        # A window of its own, not transient to the studio, so that it can be minimized
        # (Windows gives transient windows no minimize button) and has a taskbar entry.
        # Closing only hides it: the followers keep running; 실기 제어 brings it back.
        self.protocol('WM_DELETE_WINDOW', self.withdraw)
        self.resizable(False, False)
        self.followers = followers or {side: Follower(side=side) for side in SIDES}
        panel = ttk.Frame(self, padding=(18, 14, 18, 16))
        panel.grid(sticky='nsew')
        ttk.Label(panel, text='Tesollo DG-5F-M 실기 제어', style='Heading.TLabel').grid(
            row=0, column=0, columnspan=5, sticky='w')
        ttk.Label(panel, text='버튼은 "사용"에 체크된 손에 적용 · 정지(Esc)와 서보 OFF는 항상 양손 · '
                              '한 손만 보이면 다른 손은 마지막 자세 유지', style='Muted.TLabel').grid(
            row=1, column=0, columnspan=5, sticky='w', pady=(2, 0))
        buttons = (('연결 확인', 'probe', 'TButton'), ('추종 시작', 'start', 'Accent.TButton'),
                   ('추종 정지  Esc', None, 'Danger.TButton'), ('초기 자세 (0°)', 'home', 'TButton'),
                   ('서보 OFF', None, 'Danger.TButton'))
        self.buttons = {}
        for column, (text, method, style) in enumerate(buttons):
            command = ((lambda method=method: self.each(method)) if method else
                       self.stop if text.startswith('추종') else self.servo_off)
            button = ttk.Button(panel, text=text, command=command, style=style)
            button.grid(row=2, column=column, sticky='ew', pady=(12, 10), padx=(0, 6))
            self.buttons[text] = button
        panel.grid_columnconfigure(tuple(range(len(buttons))), weight=1, uniform='buttons')
        duration = ttk.Frame(panel)
        duration.grid(row=3, column=0, columnspan=5, sticky='w')
        ttk.Label(duration, text='전송 주기 (Hz)').pack(side='left')
        self.rate = tk.IntVar(self, int(RATE_HZ))
        rate = ttk.Spinbox(duration, from_=2, to=30, increment=1, width=4, textvariable=self.rate,
                           command=self.apply_rate)
        rate.pack(side='left', padx=(6, 18))
        ttk.Label(duration, text='목표 도달 시간 (ms, 주기의 1–2배 권장)').pack(side='left')
        self.duration = tk.IntVar(self, DURATION_MS)
        spinbox = ttk.Spinbox(duration, from_=30, to=1000, increment=10, width=6, textvariable=self.duration,
                              command=self.apply_duration)
        spinbox.pack(side='left', padx=6)
        for widget, apply in ((rate, self.apply_rate), (spinbox, self.apply_duration)):
            widget.bind('<Return>', lambda _event, apply=apply: apply())
            widget.bind('<FocusOut>', lambda _event, apply=apply: apply())
        gains = ttk.Frame(panel)
        gains.grid(row=4, column=0, columnspan=5, sticky='w', pady=(8, 0))
        ttk.Label(gains, text='게인 (양손)').pack(side='left', padx=(0, 6))
        self.gain_vars = {}
        for key, label, top, step in (('p', 'P', 10., .1), ('d', 'D', 10., .1),
                                      ('i', 'I', .5, .001), ('i_limit', 'I 제한', 100., .5)):
            ttk.Label(gains, text=label).pack(side='left')
            var = tk.DoubleVar(self, getattr(FOLLOW_GAINS, key))
            box = ttk.Spinbox(gains, from_=0., to=top, increment=step, width=6, textvariable=var)
            box.pack(side='left', padx=(3, 10))
            box.bind('<Return>', lambda _event: self.apply_gains())
            self.gain_vars[key] = var
        ttk.Button(gains, text='적용', command=self.apply_gains, style='Small.TButton').pack(side='left')
        ttk.Button(gains, text='공장값', command=lambda: self.apply_gains(FACTORY_GAINS),
                   style='Small.TButton').pack(side='left', padx=6)
        self.gain_text = tk.StringVar(self)
        ttk.Label(panel, textvariable=self.gain_text, style='Muted.TLabel').grid(
            row=5, column=0, columnspan=5, sticky='w', pady=(8, 0))
        self.power = tk.StringVar(self)
        ttk.Label(panel, textvariable=self.power, style='Muted.TLabel').grid(
            row=6, column=0, columnspan=5, sticky='w', pady=(2, 0))
        self.sections = {}
        for row, side in enumerate(SIDES, start=7):
            section = HandSection(panel, self.followers[side], self.toggle)
            section.grid(row=row, column=0, columnspan=5, sticky='ew', pady=(10, 0))
            self.sections[side] = section
        self.bind('<Escape>', lambda _event: self.stop())
        self.refresh()

    def enabled(self):
        return [self.followers[side] for side, section in self.sections.items() if section.enabled.get()]

    def each(self, method):
        for follower in self.enabled():
            getattr(follower, method)()

    def toggle(self, section):
        if not section.enabled.get():
            section.follower.stop()  # the servo holds where it is

    def apply_duration(self):
        try:
            milliseconds = max(30, min(1000, int(self.duration.get())))
        except (tk.TclError, ValueError):
            return
        for follower in self.followers.values():
            follower.set_duration(milliseconds)

    def apply_gains(self, gains=None):
        if gains is None:
            try:
                gains = Gains(**{key: max(0., float(var.get())) for key, var in self.gain_vars.items()})
            except (tk.TclError, ValueError):
                return
        for key, var in self.gain_vars.items():
            var.set(getattr(gains, key))
        for follower in self.followers.values():
            follower.set_gains(gains)

    def apply_rate(self):
        try:
            hz = max(2, min(30, int(self.rate.get())))
        except (tk.TclError, ValueError):
            return
        for follower in self.followers.values():
            follower.set_rate(hz)

    def submit(self, side, qpos, timestamp=None):
        """Retargeted pose of one side. Every tracked side is submitted; a disabled hand ignores it."""
        if self.sections[side].enabled.get():
            self.followers[side].submit(qpos, timestamp)

    def reacquire(self):
        """Each hand's input switched to another tracked hand: hold, then ease in."""
        for follower in self.followers.values():
            follower.reacquire()

    def measured_qpos(self):
        """{side: model qpos (rad) last read from the hand} for the connected hands."""
        poses = {side: follower.measured_qpos() for side, follower in self.followers.items()}
        return {side: qpos for side, qpos in poses.items() if qpos is not None}

    def stop(self):
        for follower in self.followers.values():
            follower.stop()

    def servo_off(self):
        for follower in self.followers.values():
            follower.servo_off()

    def show(self):
        self.deiconify()
        self.lift()
        self.focus_set()
        for follower in self.enabled():
            if not follower.snapshot()['connected']:
                follower.probe()

    def close(self):
        for follower in self.followers.values():
            follower.close()

    def refresh(self):
        states = {side: follower.snapshot() for side, follower in self.followers.items()}
        enabled = [states[side] for side, section in self.sections.items() if section.enabled.get()]
        for side, section in self.sections.items():
            section.refresh(states[side])
        totals = [state['total_ma'] for state in states.values() if state['total_ma'] is not None]
        self.power.set('' if not totals else
                       f'양손 전류 합 {sum(totals)} mA (한 전원을 같이 쓰면 이 값이 전원 부하)')
        gains = {str(state['gains']) for state in states.values()}
        self.gain_text.set(f'적용 게인: {" / ".join(sorted(gains))} (I > 0 이면 PID) · 연결 시와 재연결 시 자동 적용')
        self.buttons['추종 시작'].state(['!disabled' if any(not s['following'] for s in enabled) else 'disabled'])
        self.buttons['추종 정지  Esc'].state(['!disabled' if any(s['following'] for s in states.values())
                                          else 'disabled'])
        self.buttons['서보 OFF'].state(['!disabled' if any(s['connected'] for s in states.values()) else 'disabled'])
        self.after(100, self.refresh)
