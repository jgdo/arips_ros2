"""Vision without cameras and language model: tells what is true for the fake skills."""

from arips_rai.vision import QUESTIONS, Answer


class FakeVision:
    """answers: by the name of the check (or 'look'), an Answer or an exception instead."""

    def __init__(self, skills, **answers):
        self.automatic = set(QUESTIONS)
        self.answers = answers
        self.asked = []     # (name, description or question, what the claw held)
        self._skills = skills

    def start_command(self, text):
        pass

    def check(self, name, description, jpeg=b''):
        self.asked.append((name, description, self._skills.held))
        answer = self.answers.get(name) or self._truth(name, description)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def look(self, camera, question):
        return self.check('look', f'{camera}: {question}')

    def _truth(self, name, text) -> Answer:
        held = self._skills.held
        if name == 'outlined':
            return Answer('yes', f'A {text} is outlined.')
        if name == 'visible':
            return Answer('no', 'There is a table with nothing on it.')
        if name == 'lost':
            return Answer('yes', f'A {text} lies on the yellow base of the robot.')
        if name == 'in_claw' or text.startswith('wrist'):
            return Answer('yes' if held else 'no',
                          f'A {held} is held.' if held else 'The fingers are empty.')
        if self._skills.tilt < -80:
            return Answer('', 'The floor and the arm of the robot are visible.')
        things = ' and '.join(f'a {thing}' for thing in self._skills.objects if thing != held)
        return Answer('', f'A table with {things} is visible.')
