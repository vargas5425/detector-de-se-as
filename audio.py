import pyttsx3

class Voz:
    def __init__(self):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', 150)
        for v in self.engine.getProperty('voices'):
            if 'spanish' in v.name.lower() or 'es' in v.id.lower():
                self.engine.setProperty('voice', v.id)
                break

    def hablar(self, texto):
        print(f"🔊 Diciendo: {texto}")
        self.engine.say(texto)
        self.engine.runAndWait()
        self.engine.stop()   # 👈 IMPORTANTE: libera el motor