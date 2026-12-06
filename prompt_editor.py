"""Подготовка русского описания для генератора изображений."""
import re

MAX_PROMPT_LENGTH = 350
FORMAT_HINTS = {
    "square": "Квадратная композиция",
    "landscape": "Горизонтальная композиция",
    "vertical": "Вертикальная композиция",
}
BACKGROUND_NAMES = {
    "озера": "озеро",
    "моря": "море",
    "реки": "река",
    "леса": "лес",
    "гор": "горы",
    "неба": "небо",
    "водопада": "водопад",
}
BACKGROUND = re.compile(r"^([^,.!?;\n]+?)\s+на фоне\s+([^,.!?;\n]+)", re.IGNORECASE)
WATER_NAMES = {
    "озере": ("озера", "Озеро"),
    "реке": ("реки", "Река"),
    "море": ("моря", "Море"),
    "пруду": ("пруда", "Пруд"),
    "водохранилище": ("водохранилища", "Водохранилище"),
}
WATER_LOCATION = re.compile(
    r"^([^,.!?;\n]+?)\s+на\s+(" + "|".join(WATER_NAMES) + r")\b([^,.!?;\n]*)",
    re.IGNORECASE,
)
WATER_ACTIVITY = re.compile(
    r"\b(?:плыв|плав|плавает|плавают|куп|утк|лебед|рыб|дельфин|кит|тюлен|бобр|"
    r"лодк|катер|кораб|яхт|паром|парус|плот|сёрф|серф|л[её]д|льд|"
    r"пирс|понтон|мост|доск|сапе|берег|поверхност|волн|пейзаж|панорам)\w*|\bв\s+воде\b",
    re.IGNORECASE,
)
OUTDOORS = re.compile(r"\b(?:озер|мор[ея]|рек[аиу]|лес|гор[аыу]|поля[нх]|пейзаж|водопад|луг|берег)\w*", re.IGNORECASE)
CONDITIONS = re.compile(
    r"\b(?:дожд|снег|туман|ноч|вечер|утр|закат|рассвет|погод|солнеч|солнц|облак|облач|лун|зв[её]зд|метел|"
    r"пасмур|ясн|гр[оё]з|шторм|зим|темн|мрач|сумер|освещ|свет|неон|интерьер|"
    r"комнат|студи|окн|помещен|дом[аеу]|силуэт|ч[её]рно-бел|монохром|минимализ)\w*",
    re.IGNORECASE,
)
QUALITY = re.compile(r"\b(?:качеств|детализ|ч[её]тк|размыт|пиксел|минимализ|силуэт|наброс)\w*", re.IGNORECASE)
PORTRAIT = re.compile(r"^портрет\b", re.IGNORECASE)
FRAMING = re.compile(r"передн\w* план|задн\w* план|крупн\w* план|в полный рост|по пояс|со спины|силуэт",
                     re.IGNORECASE)
FORMAT_IN_TEXT = re.compile(r"\b(?:альбомн|горизонтальн|вертикальн|квадратн|книжн)\w*\s+"
                            r"(?:ориентац|композиц|кадр|формат)\w*", re.IGNORECASE)
FORMAT_SUFFIX = re.compile(r"(?:\.\s*|(?<=[!?])\s+)(?:" + "|".join(FORMAT_HINTS.values()) + r")\.?$")


def without_format(prompt):
    """Формат, который добавил корректор, не влияет на выбор модели."""
    return FORMAT_SUFFIX.sub("", prompt)


def update_format(prompt, image_format):
    body = without_format(prompt)
    if body == prompt:
        return prompt
    return append_detail(body, FORMAT_HINTS[image_format])


def append_detail(prompt, detail):
    separator = " " if prompt.endswith((".", "!", "?")) else ". "
    preview = f"{prompt}{separator}{detail}."
    if len(preview) <= MAX_PROMPT_LENGTH:
        return preview
    return prompt


def improve_prompt(original, corrected, image_format):
    scene = without_format(corrected).strip()
    if not scene or len(scene) > MAX_PROMPT_LENGTH:
        scene = without_format(original)
    if scene.rstrip(".").strip() == without_format(original).rstrip(".").strip():
        scene = without_format(original)

    lakeside = WATER_LOCATION.match(scene)
    if lakeside and not WATER_ACTIVITY.search(scene):
        subject, location, detail = lakeside.groups()
        shore, water = WATER_NAMES[location.lower()]
        remainder = scene[lakeside.end():]
        if FRAMING.search(scene):
            revised = f"{subject} на берегу {shore}, на суше{detail}{remainder}"
        else:
            revised = f"{subject} на переднем плане, на берегу {shore}, на суше{detail.rstrip()}. {water} на заднем плане{remainder}"
        if len(revised) <= MAX_PROMPT_LENGTH:
            scene = revised

    match = BACKGROUND.match(scene)
    if match and not FRAMING.search(scene):
        subject, background = match.groups()
        background = background.strip()
        name = BACKGROUND_NAMES.get(background.lower())
        if name:
            composition = f"{subject} на переднем плане, на заднем плане {name}"
        else:
            composition = f"{subject} на переднем плане на фоне {background}"
        revised = composition + scene[match.end():]
        if len(revised) <= MAX_PROMPT_LENGTH:
            scene = revised

    if PORTRAIT.search(scene) and not FRAMING.search(scene) and not re.search(r"акцент на", scene, re.IGNORECASE):
        scene = append_detail(scene, "Внимание на лице")
    if OUTDOORS.search(scene) and not CONDITIONS.search(scene):
        scene = append_detail(scene, "Ясная погода, солнце и облака")
    if not QUALITY.search(scene):
        scene = append_detail(scene, "Высокая детализация")
    if not FORMAT_IN_TEXT.search(scene):
        scene = append_detail(scene, FORMAT_HINTS[image_format])
    return scene
