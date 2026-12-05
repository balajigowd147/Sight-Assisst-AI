import time

import pygame
from gtts import gTTS


def speech(text, file_name="description.mp3", lang="en"):
    speech = gTTS(text, lang=lang, slow=False)
    speech.save(file_name)

    pygame.mixer.init()
    pygame.mixer.music.load(file_name)
    pygame.mixer.music.play()

    while pygame.mixer.music.get_busy():
        time.sleep(0.1)

    pygame.mixer.music.unload()
