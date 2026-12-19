"""只在 --render 时加载课程窗口，按 P 暂停，关闭窗口后在后台完成本局。"""
import pygame as pg

from tetris_gymnasium.desktop.app import App


class Playback(App):
    def __init__(self, task, seed, env, obs, info):
        self._initial = env, obs, info
        super().__init__(task, seed)
        pg.display.set_caption(f"Task {task} | AI playback | P: pause | Esc: hide")
        self.show(obs, info, False)

    def start(self):
        # App.__init__ 调用此方法。直接绑定当前这一局，避免第二次 reset。
        self.env, self.obs, self.info = self._initial

    def show(self, obs, info, done):
        if not self.running:
            return
        self.obs, self.info, self.done = obs, info, done
        self.draw()
        end = pg.time.get_ticks() + (1000 if done else 100)
        while self.paused or pg.time.get_ticks() < end:
            for event in pg.event.get():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    self.close()
                    return
                if event.type == pg.VIDEORESIZE:
                    self.event(event)
                    self.draw()
                clicked = (event.type == pg.MOUSEBUTTONDOWN and event.button == 1
                           and self.buttons["pause"].collidepoint(event.pos))
                if not done and (clicked or (event.type == pg.KEYDOWN and event.key == pg.K_p)):
                    self.paused = not self.paused
                    self.draw()
            self.clock.tick(60)

    def close(self):
        self.running = False
        pg.quit()
