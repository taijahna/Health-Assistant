from pathlib import Path
import json
import pickle
import threading
import webbrowser

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from flask import Flask, request, render_template_string

try:
    import shap
except ImportError:
    shap = None

BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)

# Назви файлів моделей мають збігатися з файлами у цій папці.
MODEL_FILES = {
    "diabetes": "diabetes_model.sav",
    "heart": "heart_disease_model.sav",
    "parkinsons": "parkinsons_model.sav",
    "breast": "breast_cancer_model.sav",
}

# Порядок ознак відповідає порядку X у твоїх Jupyter Notebook.
DISEASES = {
    "diabetes": {
        "title": "Цукровий діабет",
        "model_key": "diabetes",
        "positive": 1,
        "positive_label": "Діабет виявлено",
        "negative_label": "Діабет не виявлено",
        "positive_text": "Модель віднесла введені дані до класу: діабет.",
        "negative_text": "Модель віднесла введені дані до класу: діабет не виявлено.",
        "fields": [
            ("HighBP", "Високий артеріальний тиск", "number", 0, 1, 1),
            ("HighChol", "Високий рівень холестерину", "number", 0, 1, 1),
            ("CholCheck", "Перевірка холестерину за останні 5 років", "number", 0, 1, 1),
            ("BMI", "Індекс маси тіла (BMI)", "number", 1, 100, 32),
            ("Smoker", "Куріння (1 — так, 0 — ні)", "number", 0, 1, 1),
            ("Stroke", "Інсульт в анамнезі", "number", 0, 1, 0),
            ("HeartDiseaseorAttack", "Ішемічна хвороба серця або інфаркт", "number", 0, 1, 0),
            ("PhysActivity", "Фізична активність", "number", 0, 1, 1),
            ("Fruits", "Вживання фруктів щодня", "number", 0, 1, 1),
            ("Veggies", "Вживання овочів щодня", "number", 0, 1, 1),
            ("HvyAlcoholConsump", "Надмірне вживання алкоголю", "number", 0, 1, 0),
            ("AnyHealthcare", "Наявність медичного страхування/доступу до допомоги", "number", 0, 1, 1),
            ("NoDocbcCost", "Не було можливості звернутися до лікаря через вартість", "number", 0, 1, 0),
            ("GenHlth", "Загальний стан здоров'я (1 — відмінний, 5 — поганий)", "number", 1, 5, 3),
            ("MentHlth", "Кількість днів поганого психічного здоров'я за 30 днів", "number", 0, 30, 0),
            ("PhysHlth", "Кількість днів поганого фізичного здоров'я за 30 днів", "number", 0, 30, 0),
            ("DiffWalk", "Труднощі під час ходьби або підйому сходами", "number", 0, 1, 0),
            ("Sex", "Стать (0 — жінка, 1 — чоловік)", "number", 0, 1, 1),
            ("Age", "Вікова категорія (1–13)", "number", 1, 13, 9),
            ("Education", "Рівень освіти (1–6)", "number", 1, 6, 4),
            ("Income", "Рівень доходу (1–8)", "number", 1, 8, 5),
        ],
    },
    "heart": {
        "title": "Серцево-судинні захворювання",
        "model_key": "heart",
        "positive": 1,
        "positive_label": "Серцеве захворювання виявлено",
        "negative_label": "Серцеве захворювання не виявлено",
        "positive_text": "Модель віднесла введені дані до класу: наявність серцевого захворювання.",
        "negative_text": "Модель віднесла введені дані до класу: серцеве захворювання не виявлено.",
        "fields": [
            ("age", "Вік (роки)", "number", 1, 120, 62),
            ("sex", "Стать (1 — чоловік, 0 — жінка)", "number", 0, 1, 0),
            ("cp", "Тип болю в грудях (0–3)", "number", 0, 3, 0),
            ("trestbps", "Артеріальний тиск у спокої (мм рт. ст.)", "number", 50, 250, 140),
            ("chol", "Холестерин (мг/дл)", "number", 50, 700, 268),
            ("fbs", "Глюкоза натще понад 120 мг/дл (1 — так, 0 — ні)", "number", 0, 1, 0),
            ("restecg", "Результат ЕКГ у спокої (0–2)", "number", 0, 2, 0),
            ("thalach", "Максимальна частота серцевих скорочень", "number", 50, 250, 160),
            ("exang", "Стенокардія, спричинена навантаженням (1 — так)", "number", 0, 1, 0),
            ("oldpeak", "Депресія ST, спричинена навантаженням", "number", 0, 10, 3.6),
            ("slope", "Нахил сегмента ST (0–2)", "number", 0, 2, 0),
            ("ca", "Кількість великих судин (0–4)", "number", 0, 4, 2),
            ("thal", "Показник thal (0–3)", "number", 0, 3, 2),
        ],
    },
    "parkinsons": {
        "title": "Хвороба Паркінсона",
        "model_key": "parkinsons",
        "positive": 1,
        "positive_label": "Ознаки хвороби Паркінсона виявлено",
        "negative_label": "Ознаки хвороби Паркінсона не виявлено",
        "positive_text": "Модель віднесла введені дані до класу: ознаки, пов'язані з хворобою Паркінсона.",
        "negative_text": "Модель віднесла введені дані до класу: ознаки хвороби Паркінсона не виявлено.",
        "fields": [
            ("MDVP:Fo(Hz)", "MDVP:Fo(Hz)", "number", None, None, 197.076),
            ("MDVP:Fhi(Hz)", "MDVP:Fhi(Hz)", "number", None, None, 206.896),
            ("MDVP:Flo(Hz)", "MDVP:Flo(Hz)", "number", None, None, 192.055),
            ("MDVP:Jitter(%)", "MDVP:Jitter(%)", "number", None, None, 0.00289),
            ("MDVP:Jitter(Abs)", "MDVP:Jitter(Abs)", "number", None, None, 0.00001),
            ("MDVP:RAP", "MDVP:RAP", "number", None, None, 0.00166),
            ("MDVP:PPQ", "MDVP:PPQ", "number", None, None, 0.00168),
            ("Jitter:DDP", "Jitter:DDP", "number", None, None, 0.00498),
            ("MDVP:Shimmer", "MDVP:Shimmer", "number", None, None, 0.01098),
            ("MDVP:Shimmer(dB)", "MDVP:Shimmer(dB)", "number", None, None, 0.097),
            ("Shimmer:APQ3", "Shimmer:APQ3", "number", None, None, 0.00563),
            ("Shimmer:APQ5", "Shimmer:APQ5", "number", None, None, 0.00680),
            ("MDVP:APQ", "MDVP:APQ", "number", None, None, 0.00802),
            ("Shimmer:DDA", "Shimmer:DDA", "number", None, None, 0.01689),
            ("NHR", "NHR", "number", None, None, 0.00339),
            ("HNR", "HNR", "number", None, None, 26.775),
            ("RPDE", "RPDE", "number", None, None, 0.422229),
            ("DFA", "DFA", "number", None, None, 0.741367),
            ("spread1", "spread1", "number", None, None, -7.3483),
            ("spread2", "spread2", "number", None, None, 0.177551),
            ("D2", "D2", "number", None, None, 1.743867),
            ("PPE", "PPE", "number", None, None, 0.085569),
        ],
    },
    "breast": {
        "title": "Рак молочної залози",
        "model_key": "breast",
        # У sklearn load_breast_cancer: 0 = malignant, 1 = benign.
        "positive": 0,
        "positive_label": "Злоякісна пухлина (malignant)",
        "negative_label": "Доброякісна пухлина (benign)",
        "positive_text": "Модель класифікувала зразок як злоякісну пухлину (malignant).",
        "negative_text": "Модель класифікувала зразок як доброякісну пухлину (benign).",
        "fields": [
            ("mean_radius", "Mean radius", "number", None, None, 13.54),
            ("mean_texture", "Mean texture", "number", None, None, 14.36),
            ("mean_perimeter", "Mean perimeter", "number", None, None, 87.46),
            ("mean_area", "Mean area", "number", None, None, 566.3),
            ("mean_smoothness", "Mean smoothness", "number", None, None, 0.09779),
            ("mean_compactness", "Mean compactness", "number", None, None, 0.08129),
            ("mean_concavity", "Mean concavity", "number", None, None, 0.06664),
            ("mean_concave_points", "Mean concave points", "number", None, None, 0.04781),
            ("mean_symmetry", "Mean symmetry", "number", None, None, 0.1885),
            ("mean_fractal_dimension", "Mean fractal dimension", "number", None, None, 0.05766),
            ("radius_error", "Radius error", "number", None, None, 0.2699),
            ("texture_error", "Texture error", "number", None, None, 0.7886),
            ("perimeter_error", "Perimeter error", "number", None, None, 2.058),
            ("area_error", "Area error", "number", None, None, 23.56),
            ("smoothness_error", "Smoothness error", "number", None, None, 0.008462),
            ("compactness_error", "Compactness error", "number", None, None, 0.0146),
            ("concavity_error", "Concavity error", "number", None, None, 0.02387),
            ("concave_points_error", "Concave points error", "number", None, None, 0.01315),
            ("symmetry_error", "Symmetry error", "number", None, None, 0.0198),
            ("fractal_dimension_error", "Fractal dimension error", "number", None, None, 0.0023),
            ("worst_radius", "Worst radius", "number", None, None, 15.11),
            ("worst_texture", "Worst texture", "number", None, None, 19.26),
            ("worst_perimeter", "Worst perimeter", "number", None, None, 99.7),
            ("worst_area", "Worst area", "number", None, None, 711.2),
            ("worst_smoothness", "Worst smoothness", "number", None, None, 0.144),
            ("worst_compactness", "Worst compactness", "number", None, None, 0.1773),
            ("worst_concavity", "Worst concavity", "number", None, None, 0.239),
            ("worst_concave_points", "Worst concave points", "number", None, None, 0.1288),
            ("worst_symmetry", "Worst symmetry", "number", None, None, 0.2977),
            ("worst_fractal_dimension", "Worst fractal dimension", "number", None, None, 0.07259),
        ],
    },
}

# Довідкова інформація для користувача. Це загальні освітні відомості,
# а не персональна медична рекомендація.
DISEASE_INFO = {
    "diabetes": {
        "description": "Цукровий діабет — хронічне порушення обміну речовин, за якого рівень глюкози в крові тривалий час підвищений через недостатнє вироблення інсуліну або порушення його дії.",
        "symptoms": "Можливі прояви: підвищена спрага, часте сечовипускання, втома, посилений голод, затуманення зору. На ранніх етапах діабет 2 типу може не мати помітних симптомів.",
        "risks": "До факторів ризику діабету 2 типу належать надмірна маса тіла, низька фізична активність, сімейна історія діабету та деякі метаболічні порушення.",
        "prevention": "Збалансоване харчування, регулярна фізична активність, підтримання здорової маси тіла та перевірка рівня глюкози відповідно до рекомендацій лікаря можуть допомогти знизити ризик або вчасно виявити захворювання.",
        "care": "Зверніться до лікаря для оцінки симптомів або факторів ризику та лабораторного обстеження. Раптова виражена слабкість, блювання, сплутаність свідомості чи порушення дихання потребують невідкладної медичної допомоги."
    },
    "heart": {
        "description": "Серцево-судинні захворювання — група станів, що уражають серце та кровоносні судини. До них належать, зокрема, ішемічна хвороба серця, інфаркт та інсульт.",
        "symptoms": "Можливі прояви залежать від стану: біль або дискомфорт у грудях, задишка, серцебиття, запаморочення, набряки чи незвична втома. Деякі порушення тривалий час можуть не проявлятися.",
        "risks": "Важливі фактори ризику: підвищений артеріальний тиск, порушення ліпідного обміну, куріння, діабет, низька фізична активність, незбалансоване харчування та сімейна історія серцево-судинних хвороб.",
        "prevention": "Корисними є відмова від куріння, регулярна рухова активність, збалансоване харчування, контроль артеріального тиску, холестерину та глюкози, а також дотримання призначень лікаря.",
        "care": "Новий або повторюваний біль у грудях, задишка чи непритомність потребують медичної оцінки. Раптовий сильний біль у грудях, виражена задишка або ознаки інсульту — привід негайно викликати екстрену допомогу."
    },
    "parkinsons": {
        "description": "Хвороба Паркінсона — прогресуюче неврологічне захворювання, пов'язане зі змінами в нервових клітинах мозку, які беруть участь у контролі рухів.",
        "symptoms": "До основних рухових проявів належать тремор у спокої, уповільнення рухів, м'язова скутість і порушення рівноваги. Також можуть виникати порушення сну, нюху, настрою та роботи кишківника.",
        "risks": "Ризик пов'язаний із поєднанням вікових, генетичних та можливих середовищних чинників. Наявність окремого фактора не означає, що людина обов'язково захворіє.",
        "prevention": "Наразі немає доведеного способу гарантовано запобігти хворобі Паркінсона. Фізична активність і загальна турбота про здоров'я корисні, але не гарантують профілактики.",
        "care": "Якщо з'явилися стійкий тремор, уповільнення рухів або скутість, варто звернутися до сімейного лікаря чи невролога. Результат цієї системи не може підтвердити або виключити хворобу."
    },
    "breast": {
        "description": "Рак молочної залози — злоякісне новоутворення, що розвивається з клітин тканин молочної залози. Виявлення змін потребує клінічного обстеження.",
        "symptoms": "Можливі ознаки: нове ущільнення в молочній залозі або пахвовій ділянці, зміна форми чи розміру грудей, втягнення соска, незвичні виділення або зміни шкіри. Такі прояви можуть мати й незлоякісні причини.",
        "risks": "Фактори ризику включають старший вік, сімейну історію раку молочної залози, певні спадкові генетичні зміни, гормональні та репродуктивні чинники. Водночас захворювання може виникати й без відомих факторів ризику.",
        "prevention": "Важливі поінформованість про звичний стан молочних залоз, увага до нових змін і проходження рекомендованого скринінгу з урахуванням віку та індивідуального ризику.",
        "care": "За появи нового ущільнення, виділень із соска або інших незвичних змін зверніться до лікаря, навіть якщо немає болю. Для встановлення діагнозу можуть знадобитися огляд, візуалізаційні дослідження та біопсія."
    }
}


# Пояснення полів форми: одиниці та короткі підказки для користувача.
FIELD_HELP = {'HighBP': ('Чи повідомлялося раніше про високий артеріальний тиск?', 'Так / ні'), 'HighChol': ('Чи зазначався раніше підвищений рівень холестерину?', 'Так / ні'), 'CholCheck': ('Чи перевіряли рівень холестерину протягом останніх 5 років?', 'Так / ні'), 'BMI': ('Індекс маси тіла: маса тіла (кг) / зріст² (м²).', 'кг/м²'), 'Smoker': ('Чи викурено щонайменше 100 сигарет за життя? Таке визначення використане у вихідному наборі даних.', 'Так / ні'), 'Stroke': ('Чи був інсульт в анамнезі?', 'Так / ні'), 'HeartDiseaseorAttack': ('Чи повідомлялося про ішемічну хворобу серця або інфаркт?', 'Так / ні'), 'PhysActivity': ('Чи була фізична активність поза роботою протягом останнього місяця?', 'Так / ні'), 'Fruits': ('Чи вживалися фрукти щодня?', 'Так / ні'), 'Veggies': ('Чи вживалися овочі щодня?', 'Так / ні'), 'HvyAlcoholConsump': ('Бінарна ознака надмірного вживання алкоголю за визначенням датасету.', 'Так / ні'), 'AnyHealthcare': ('Чи є медичне страхування або інший доступ до медичної допомоги?', 'Так / ні'), 'NoDocbcCost': ('Чи траплялося протягом останніх 12 місяців не звертатися до лікаря через вартість?', 'Так / ні'), 'GenHlth': ("Самооцінка загального стану здоров'я: 1 — відмінний, 5 — поганий.", 'Категорія 1–5'), 'MentHlth': ("Кількість днів за останні 30 днів, коли психічне здоров'я було не найкращим.", 'днів (0–30)'), 'PhysHlth': ("Кількість днів за останні 30 днів, коли фізичне здоров'я було не найкращим.", 'днів (0–30)'), 'DiffWalk': ('Чи є серйозні труднощі під час ходьби або підйому сходами?', 'Так / ні'), 'Sex': ('Кодування датасету: 0 — жінка, 1 — чоловік.', 'Категорія 0–1'), 'Age': ('Вікова група за кодуванням датасету, а не вік у роках. Категорії 1–13 відповідають інтервалам віку.', 'Категорія 1–13'), 'Education': ('Рівень освіти за порядковою шкалою вихідного датасету.', 'Категорія 1–6'), 'Income': ('Категорія доходу за порядковою шкалою вихідного датасету.', 'Категорія 1–8'), 'age': ('Повний вік людини.', 'років'), 'sex': ('Кодування датасету: 0 — жінка, 1 — чоловік.', 'Категорія 0–1'), 'cp': ('Тип болю в грудях за категоріями датасету (0–3). Вводьте код із використаного набору даних.', 'Категорія 0–3'), 'trestbps': ('Систолічний артеріальний тиск у стані спокою.', 'мм рт. ст.'), 'chol': ('Загальний холестерин у сироватці крові.', 'мг/дл'), 'fbs': ('1 — рівень глюкози натще понад 120 мг/дл; 0 — ні.', 'Так / ні'), 'restecg': ('Категоріальний результат електрокардіографії у спокої за кодуванням датасету.', 'Категорія 0–2'), 'thalach': ('Максимальна частота серцевих скорочень, досягнута під час тесту.', 'ударів/хв'), 'exang': ('Чи виникала стенокардія під час фізичного навантаження?', 'Так / ні'), 'oldpeak': ('Депресія сегмента ST, спричинена навантаженням, відносно стану спокою.', 'умовні одиниці датасету'), 'slope': ('Нахил пікового сегмента ST за категоріями вихідного набору даних.', 'Категорія 0–2'), 'ca': ('Кількість великих судин, забарвлених під час флюороскопії.', 'кількість (0–4)'), 'thal': ('Категоріальний показник thal згідно з кодуванням датасету.', 'Категорія 0–3'), 'MDVP:Fo(Hz)': ('Середня основна частота голосу.', 'Гц'), 'MDVP:Fhi(Hz)': ('Максимальна основна частота голосу.', 'Гц'), 'MDVP:Flo(Hz)': ('Мінімальна основна частота голосу.', 'Гц'), 'MDVP:Jitter(%)': ('Відносна варіація періоду основного тону (jitter). Вводьте десяткове значення, не число у відсотках.', 'відносна величина'), 'MDVP:Jitter(Abs)': ('Абсолютна варіація періоду основного тону.', 'с'), 'MDVP:RAP': ('Показник локальної варіації періоду основного тону.', 'відносна величина'), 'MDVP:PPQ': ("Показник п'ятиперіодної варіації періоду основного тону.", 'відносна величина'), 'Jitter:DDP': ('Похідний показник варіації періоду основного тону.', 'відносна величина'), 'MDVP:Shimmer': ('Відносна варіація амплітуди голосового сигналу.', 'відносна величина'), 'MDVP:Shimmer(dB)': ('Варіація амплітуди голосового сигналу у децибелах.', 'дБ'), 'Shimmer:APQ3': ('Тривиперіодний показник варіації амплітуди.', 'відносна величина'), 'Shimmer:APQ5': ("П'ятивиперіодний показник варіації амплітуди.", 'відносна величина'), 'MDVP:APQ': ('Середній показник варіації амплітуди голосового сигналу.', 'відносна величина'), 'Shimmer:DDA': ('Похідний показник варіації амплітуди.', 'відносна величина'), 'NHR': ('Співвідношення шуму до гармонік у голосовому сигналі.', 'відносна величина'), 'HNR': ('Співвідношення гармонік до шуму.', 'дБ'), 'RPDE': ('Нелінійна характеристика періодичності голосового сигналу.', 'безрозмірна величина'), 'DFA': ('Показник фрактального масштабування сигналу.', 'безрозмірна величина'), 'spread1': ("Нелінійний показник розподілу основної частоти; може бути від'ємним.", 'безрозмірна величина'), 'spread2': ('Нелінійний показник розподілу основної частоти.', 'безрозмірна величина'), 'D2': ('Нелінійна характеристика динаміки голосового сигналу.', 'безрозмірна величина'), 'PPE': ('Показник ентропії основної частоти.', 'безрозмірна величина'), 'mean_radius': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм'), 'mean_texture': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'умовна шкала інтенсивності'), 'mean_perimeter': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм'), 'mean_area': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм²'), 'mean_smoothness': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'mean_compactness': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'mean_concavity': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'mean_concave_points': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'mean_symmetry': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'mean_fractal_dimension': ('Середнє значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'radius_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм'), 'texture_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'умовна шкала інтенсивності'), 'perimeter_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм'), 'area_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм²'), 'smoothness_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'compactness_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'concavity_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'concave_points_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'symmetry_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'fractal_dimension_error': ('Оцінка стандартної похибки ознаки. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'worst_radius': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм'), 'worst_texture': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'умовна шкала інтенсивності'), 'worst_perimeter': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм'), 'worst_area': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'мм²'), 'worst_smoothness': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'worst_compactness': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'worst_concavity': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'worst_concave_points': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'worst_symmetry': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина'), 'worst_fractal_dimension': ('Найбільше значення ознаки у зразку. Параметр має відповідати значенню, отриманому під час аналізу зразка.', 'безрозмірна величина')}


# Відповідність фактичним колонкам Diabetes Health Indicators dataset.
# Перевір, що назви й порядок збігаються з X.columns у своєму ноутбуці.
DIABETES_FEATURES = [
    "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
    "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
    "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
    "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"
]

# Фактичний порядок стандартного Parkinsons UCI dataset (без name і status).
PARKINSONS_FEATURES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)", "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA",
    "spread1", "spread2", "D2", "PPE"
]

models = {}
model_errors = {}
for key, filename in MODEL_FILES.items():
    path = BASE_DIR / filename
    try:
        with path.open("rb") as file:
            models[key] = pickle.load(file)
    except Exception as exc:
        model_errors[key] = f"{filename}: {exc}"

def get_attention_flags(disease_key, raw_values):
    """Return explanatory flags for selected, defensible reference indicators.

    These checks are separate from the ML prediction and never change model input.
    """
    flags = {}

    def number(name):
        try:
            value = float(str(raw_values.get(name, "")).strip().replace(",", "."))
            return value if np.isfinite(value) else None
        except (TypeError, ValueError):
            return None

    if disease_key == "diabetes":
        bmi = number("BMI")
        if bmi is not None and bmi >= 25:
            if bmi >= 30:
                flags["BMI"] = "BMI ≥ 30: значення відповідає категорії ожиріння за класифікацією BMI для дорослих. Це скринінговий орієнтир, а не діагноз."
            else:
                flags["BMI"] = "BMI ≥ 25: значення вище межі нормальної маси тіла для дорослих. BMI є орієнтовним показником."
        if number("HighBP") == 1:
            flags["HighBP"] = "У введених даних зазначено наявність високого артеріального тиску. Це фактор, позначений у вихідному датасеті."
        if number("HighChol") == 1:
            flags["HighChol"] = "У введених даних зазначено високий рівень холестерину. Це фактор, позначений у вихідному датасеті."

    elif disease_key == "heart":
        systolic = number("trestbps")
        if systolic is not None and systolic >= 130:
            flags["trestbps"] = "Систолічний тиск ≥ 130 мм рт. ст. — показник потребує уваги та оцінки разом із діастолічним тиском і клінічним контекстом."
        cholesterol = number("chol")
        if cholesterol is not None and cholesterol >= 200:
            flags["chol"] = "Загальний холестерин ≥ 200 мг/дл — вище бажаного орієнтира для загального холестерину. Інтерпретація залежить від ліпідного профілю та індивідуального ризику."

    return flags


# Simple consistency checks for feature counts.
EXPECTED_COUNTS = {"diabetes": 21, "heart": 13, "parkinsons": 22, "breast": 30}


INTEGER_FIELDS = {
    "diabetes": {"HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
                 "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
                 "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost",
                 "GenHlth", "MentHlth", "PhysHlth", "DiffWalk", "Sex",
                 "Age", "Education", "Income"},
    "heart": {"age", "sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"},
    "parkinsons": set(),
    "breast": set(),
}
BINARY_FIELDS = {
    "diabetes": {"HighBP", "HighChol", "CholCheck", "Smoker", "Stroke",
                 "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies",
                 "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "DiffWalk", "Sex"},
    "heart": {"sex", "fbs", "exang"},
    "parkinsons": set(),
    "breast": set(),
}
NONNEGATIVE_FIELDS = {
    "diabetes": {"BMI", "MentHlth", "PhysHlth"},
    "heart": {"age", "trestbps", "chol", "thalach", "oldpeak", "ca"},
    # spread1 is a signed nonlinear feature and legitimately contains negative values.
    "parkinsons": set(PARKINSONS_FEATURES) - {"spread1"},
    "breast": {field[0] for field in DISEASES["breast"]["fields"]},
}

# Additional conservative bounds where the source dataset defines a clear scale.
# For Parkinson's and breast-cancer continuous measurements, only non-negativity
# is enforced (except Parkinson's spread1); arbitrary clinical cut-offs are avoided.
FIELD_LIMITS = {
    "diabetes": {"BMI": (1, 100), "MentHlth": (0, 30), "PhysHlth": (0, 30)},
    "heart": {"age": (1, 120), "trestbps": (50, 250), "chol": (50, 700),
              "thalach": (50, 250), "oldpeak": (0, 10)},
    "parkinsons": {},
    "breast": {},
}


# Фонові вибірки для SHAP відтворюються з тих самих датасетів і
# параметрів train_test_split, які використані в навчальних ноутбуках.
SHAP_BACKGROUND_SIZE = 50
shap_backgrounds = {}
shap_background_errors = {}
shap_explainers = {}


def prepare_shap_backgrounds():
    if shap is None:
        return

    datasets = {}

    try:
        data = pd.read_csv(BASE_DIR / "diabetes.csv")
        X = data.drop(columns="Diabetes_binary")
        y = data["Diabetes_binary"]
        if list(X.columns) != DIABETES_FEATURES:
            raise ValueError("Порядок ознак у diabetes.csv не відповідає навчанню моделі.")
        X_train, _, _, _ = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=2
        )
        datasets["diabetes"] = X_train
    except Exception as exc:
        shap_background_errors["diabetes"] = str(exc)

    try:
        data = pd.read_csv(BASE_DIR / "heart.csv")
        X = data.drop(columns="target")
        y = data["target"]
        X_train, _, _, _ = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=2
        )
        datasets["heart"] = X_train
    except Exception as exc:
        shap_background_errors["heart"] = str(exc)

    try:
        data = pd.read_csv(BASE_DIR / "parkinsons.csv")
        X = data.drop(columns=["name", "status"])
        y = data["status"]
        X_train, _, _, _ = train_test_split(
            X, y, test_size=0.2, random_state=2
        )
        datasets["parkinsons"] = X_train
    except Exception as exc:
        shap_background_errors["parkinsons"] = str(exc)

    try:
        breast_data = load_breast_cancer()
        X = pd.DataFrame(breast_data.data, columns=breast_data.feature_names)
        y = pd.Series(breast_data.target)
        X_train, _, _, _ = train_test_split(
            X, y, test_size=0.2, random_state=2
        )
        datasets["breast"] = X_train
    except Exception as exc:
        shap_background_errors["breast"] = str(exc)

    for key, X_train in datasets.items():
        expected = EXPECTED_COUNTS[key]
        if X_train.shape[1] != expected:
            shap_background_errors[key] = (
                f"Очікувалося {expected} ознак, отримано {X_train.shape[1]}."
            )
            continue
        shap_backgrounds[key] = X_train.sample(
            n=min(SHAP_BACKGROUND_SIZE, len(X_train)),
            random_state=2
        )


def explain_prediction(disease_key, values, prediction):
    """Пояснює внесок ознак у вихід моделі для прогнозованого класу."""
    disease = DISEASES[disease_key]
    predicted_label = (
        disease["positive_label"]
        if prediction == disease["positive"]
        else disease["negative_label"]
    )
    if shap is None:
        return None, "Для відображення пояснення потрібно встановити бібліотеку SHAP."

    if disease_key not in shap_backgrounds:
        detail = shap_background_errors.get(disease_key)
        note = "Не вдалося підготувати фонові дані для пояснення SHAP."
        if detail:
            note += f" Причина: {detail}"
        return None, note

    try:
        model = models[disease_key]
        background = shap_backgrounds[disease_key]

        if disease_key not in shap_explainers:
            shap_explainers[disease_key] = shap.LinearExplainer(model, background)

        # Назви колонок збережені такими самими, як у навчальному датасеті.
        input_frame = pd.DataFrame([values], columns=background.columns)
        explanation = shap_explainers[disease_key](input_frame)
        shap_values = explanation.values
        classes = list(model.classes_)
        class_index = classes.index(prediction)

        if isinstance(shap_values, list):
            contributions = np.asarray(shap_values[class_index]).reshape(-1)
        else:
            contributions = np.asarray(shap_values)
            if contributions.ndim == 3:
                if contributions.shape[-1] == len(classes):
                    contributions = contributions[0, :, class_index]
                elif contributions.shape[0] == len(classes):
                    contributions = contributions[class_index, 0, :]
                else:
                    raise ValueError("Невідомий формат результату SHAP.")
            else:
                contributions = contributions.reshape(-1)
                # Для бінарної LinearExplainer одновимірні значення
                # відповідають класу classes[1]. Для класу classes[0]
                # напрям внесків потрібно інвертувати.
                if len(classes) == 2 and class_index == 0:
                    contributions = -contributions

        if len(contributions) != len(DISEASES[disease_key]["fields"]):
            raise ValueError("Кількість SHAP-значень не відповідає кількості ознак.")

        labels = [field[1] for field in DISEASES[disease_key]["fields"]]
        ranked = sorted(
            zip(labels, contributions),
            key=lambda item: abs(float(item[1])),
            reverse=True
        )[:8]

        max_abs = max((abs(float(value)) for _, value in ranked), default=0.0)
        shap_data = []
        for label, value in ranked:
            value = float(value)
            shap_data.append({
                "label": label,
                "value_text": f"{value:+.4f}",
                "width": (abs(value) / max_abs * 100) if max_abs else 0,
                "supports": value >= 0,
                "direction": (
                    f"Підтримує результат «{predicted_label}»"
                    if value >= 0 else
                    f"Послаблює результат «{predicted_label}»"
                )
            })

        note = (
            "SHAP показує внесок кожного показника у вихід моделі "
            "відносно фонового набору даних. Це не відсоток і не "
            "самостійна медична оцінка ризику."
        )
        return shap_data, note

    except Exception as exc:
        return None, f"Не вдалося сформувати пояснення SHAP: {exc}"


prepare_shap_backgrounds()


def load_demo_patient_cards():
    """Load fixed, validated demonstration profiles from patient_cards/*.json."""
    cards = {key: [] for key in DISEASES}
    errors = {}
    cards_dir = BASE_DIR / "patient_cards"

    for key, disease in DISEASES.items():
        path = cards_dir / f"{key}.json"
        try:
            raw_cards = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw_cards, list) or not raw_cards:
                raise ValueError("Файл карток порожній або має неправильний формат.")

            expected_names = [field[0] for field in disease["fields"]]
            for card in raw_cards:
                if not isinstance(card, dict) or not isinstance(card.get("values"), dict):
                    raise ValueError("Некоректна структура картки.")
                values = card["values"]
                if set(values) != set(expected_names):
                    raise ValueError("Набір ознак картки не відповідає обраній моделі.")

                normalized = {}
                for name in expected_names:
                    value = float(values[name])
                    if not np.isfinite(value):
                        raise ValueError(f"Ознака {name} містить некоректне число.")
                    normalized[name] = int(value) if name in INTEGER_FIELDS[key] else value
                card["values"] = normalized

            cards[key] = raw_cards
        except Exception as exc:
            errors[key] = f"Не вдалося завантажити {path.name}: {exc}"

    return cards, errors


DEMO_PATIENT_CARDS, DEMO_CARD_ERRORS = load_demo_patient_cards()

PAGE = r"""
<!doctype html>
<html lang="uk">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Health Assistant</title>
  <style>
    :root {
      --navy: #17354f;
      --navy-deep: #102a40;
      --teal: #23877f;
      --teal-dark: #176b65;
      --bg: #f3f6f9;
      --surface: #ffffff;
      --surface-soft: #f7f9fb;
      --text: #203447;
      --muted: #718294;
      --line: #e2e9ef;
      --success: #27836d;
      --warning: #b77b2c;
      --danger: #b94c4c;
      --shadow: 0 8px 28px rgba(25, 52, 75, .07);
    }

    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, "Segoe UI", Arial, sans-serif;
      background: var(--bg);
      color: var(--text);
    }
    .app-shell {
      min-height: 100vh;
      display: grid;
      grid-template-columns: 270px minmax(0, 1fr);
    }

    /* Ліва навігаційна панель */
    .sidebar {
      background: linear-gradient(180deg, var(--navy) 0%, var(--navy-deep) 100%);
      color: #fff;
      padding: 28px 18px 20px;
      display: flex;
      flex-direction: column;
      min-height: 100vh;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 2px 8px 30px;
      border-bottom: 1px solid rgba(255,255,255,.12);
    }
    .brand-mark {
      width: 42px;
      height: 42px;
      border-radius: 13px;
      background: #2d8c84;
      display: grid;
      place-items: center;
      font-size: 25px;
      font-weight: 700;
      color: white;
      box-shadow: 0 5px 15px rgba(0,0,0,.15);
    }
    .brand-name { font-size: 17px; font-weight: 700; letter-spacing: .1px; color: #243746; }
    .brand-caption {
      display: block;
      margin-top: 4px;
      color: #a9bdcc;
      font-size: 10px;
      letter-spacing: 1.1px;
      text-transform: uppercase;
    }
    .nav-heading {
      margin: 29px 10px 12px;
      color: #91a9ba;
      font-size: 10px;
      font-weight: 700;
      letter-spacing: 1.3px;
    }
    .nav-list { display: grid; gap: 7px; }
    .nav-item {
      display: flex;
      align-items: center;
      gap: 12px;
      min-height: 49px;
      padding: 11px 12px;
      color: #d6e2ea;
      text-decoration: none;
      border: 1px solid transparent;
      border-radius: 11px;
      font-size: 13px;
      line-height: 1.35;
      transition: .18s ease;
    }
    .nav-item:hover {
      background: rgba(255,255,255,.08);
      color: white;
    }
    .nav-item.active {
      background: rgba(64, 166, 153, .19);
      border-color: rgba(113, 205, 190, .27);
      color: #fff;
      box-shadow: inset 3px 0 #62c2b2;
    }
    .nav-icon {
      width: 28px;
      height: 28px;
      flex: 0 0 28px;
      display: grid;
      place-items: center;
      border-radius: 8px;
      background: rgba(255,255,255,.09);
      color: #9edbd1;
      font-size: 17px;
    }
    .sidebar-bottom {
      margin-top: auto;
      padding: 18px 10px 4px;
      border-top: 1px solid rgba(255,255,255,.12);
      color: #a9bdcc;
      font-size: 11px;
      line-height: 1.6;
    }
    .online-dot {
      display: inline-block;
      width: 7px;
      height: 7px;
      margin-right: 7px;
      border-radius: 50%;
      background: #65c5a5;
      box-shadow: 0 0 0 4px rgba(101,197,165,.12);
    }

    /* Права робоча область */
    .main-area { min-width: 0; padding: 30px clamp(20px, 4vw, 54px) 42px; }
    .topbar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 20px;
      margin-bottom: 27px;
    }
    .eyebrow {
      margin: 0 0 8px;
      color: var(--teal-dark);
      font-size: 10px;
      font-weight: 800;
      letter-spacing: 1.35px;
      text-transform: uppercase;
    }
    h1 {
      margin: 0;
      color: var(--navy);
      font-size: clamp(24px, 3vw, 31px);
      line-height: 1.2;
      font-weight: 700;
    }
    .subtitle {
      margin: 9px 0 0;
      color: var(--muted);
      font-size: 13px;
      line-height: 1.55;
    }
    .system-label {
      white-space: nowrap;
      border: 1px solid #dce8e9;
      background: #edf6f5;
      color: #35766f;
      border-radius: 30px;
      padding: 9px 13px;
      font-size: 11px;
      font-weight: 650;
    }
    .content-card {
      background: var(--surface);
      border: 1px solid #e8edf1;
      border-radius: 17px;
      box-shadow: var(--shadow);
      padding: clamp(19px, 3vw, 29px);
    }
    .section-head {
      display: flex;
      justify-content: space-between;
      align-items: flex-start;
      gap: 15px;
      padding-bottom: 18px;
      border-bottom: 1px solid var(--line);
    }
    h2 { margin: 0; color: var(--navy); font-size: 17px; }
    .section-note { margin: 6px 0 0; color: var(--muted); font-size: 12px; line-height: 1.5; }
    .patient-card-panel {
      margin-top: 21px;
      padding: 17px 18px;
      border: 1px solid #dce9e8;
      border-radius: 12px;
      background: #f7fbfa;
    }
    .patient-card-panel h3 { margin: 0; color: var(--navy); font-size: 14px; }
    .patient-card-panel p { margin: 6px 0 12px; color: var(--muted); font-size: 11px; line-height: 1.55; }
    .patient-card-controls { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .patient-card-controls select {
      flex: 1 1 240px; min-width: 0; height: 42px; padding: 0 11px;
      border: 1px solid #d8e1e8; border-radius: 9px; background: #fff;
      color: var(--text); font: inherit; font-size: 12px;
    }
    .patient-card-controls button { padding: 12px 16px; }
    .patient-card-status { margin-top: 9px; color: #35766f; font-size: 10px; line-height: 1.5; }
    .patient-card-error { color: #a45b3a; }
    .field-count {
      flex: 0 0 auto;
      padding: 7px 10px;
      border-radius: 8px;
      background: #eef5f6;
      color: #36766f;
      font-size: 11px;
      font-weight: 700;
    }
    .fields {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 17px 20px;
      padding-top: 22px;
    }
    .field-label {
      display: block;
      color: #40566a;
      font-size: 12px;
      font-weight: 650;
      line-height: 1.4;
    }
    input[type=number] {
      display: block;
      width: 100%;
      height: 43px;
      margin-top: 7px;
      padding: 0 12px;
      border: 1px solid #d8e1e8;
      border-radius: 9px;
      outline: none;
      background: #fbfcfd;
      color: var(--text);
      font: inherit;
      font-size: 13px;
      transition: .18s ease;
    }
    input[type=number]:hover { border-color: #b8cbd3; }
    input[type=number]:focus {
      border-color: #58a99e;
      background: #fff;
      box-shadow: 0 0 0 3px rgba(54, 151, 139, .12);
    }
    input[type=number]:out-of-range {
      border-color: #c45b55;
      background: #fff6f5;
      box-shadow: 0 0 0 2px rgba(196,91,85,.10);
    }
    input[type=number].invalid-field {
      border-color: #c44545 !important;
      background: #fff1f0 !important;
      box-shadow: 0 0 0 2px rgba(196,69,69,.12) !important;
    }
    .radio-options { display:flex; flex-wrap:wrap; gap:10px; margin-top:9px; }
    .radio-option { display:inline-flex; align-items:center; gap:7px; padding:9px 13px; border:1px solid #d8e1e8; border-radius:9px; background:#fbfcfd; color:#40566a; cursor:pointer; font-size:12px; font-weight:600; }
    .radio-option:has(input:checked) { border-color:#58a99e; background:#edf7f5; color:#176b65; }
    .radio-option input { accent-color:#23877f; margin:0; }
    .radio-options.invalid-field .radio-option { border-color:#c44545; background:#fff1f0; }
    .validation-message { display:none; margin-top:6px; color:#b33d3d; font-size:10px; font-weight:600; }
    .validation-message.visible { display:block; }
    .field-label.attention input {
      border-color: #d69a45;
      background: #fffaf1;
      box-shadow: 0 0 0 2px rgba(214,154,69,.10);
    }

    .field-meta { display: block; margin-top: 5px; color: #82919e; font-size: 10px; font-weight: 400; line-height: 1.45; }
    .field-unit { display: inline-block; margin-top: 4px; color: #35766f; font-size: 10px; font-weight: 700; }
    .home-grid { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 18px; margin-top: 24px; }
    .home-card { display: block; padding: 22px; border: 1px solid #e1e9ee; border-radius: 14px; background: #fff; color: inherit; text-decoration: none; transition: .18s ease; }
    .home-card:hover { border-color: #8bc5bd; box-shadow: var(--shadow); transform: translateY(-2px); }
    .home-icon { width: 42px; height: 42px; display: grid; place-items: center; border-radius: 12px; background: #edf6f5; color: #267d75; font-size: 22px; }
    .home-card h2 { margin-top: 15px; font-size: 16px; }
    .home-card p { margin: 8px 0 0; color: var(--muted); font-size: 12px; line-height: 1.55; }
    .home-link { display: inline-block; margin-top: 16px; color: var(--teal-dark); font-size: 12px; font-weight: 700; }
    .home-intro { padding: 24px; border: 1px solid #dce9e8; border-radius: 15px; background: linear-gradient(135deg,#f4faf9,#f7f9fb); }
    .home-intro p { margin: 10px 0 0; color: #637789; font-size: 13px; line-height: 1.7; }
    .home-note { margin-top: 22px; color: #8493a0; font-size: 11px; line-height: 1.6; }

    .field-warning {
      display: block;
      margin-top: 6px;
      color: #95651f;
      font-size: 10px;
      font-weight: 500;
      line-height: 1.45;
    }
    .attention-summary {
      margin-top: 20px;
      padding: 15px 17px;
      border: 1px solid #f0dfbd;
      border-left: 4px solid #d69a45;
      border-radius: 11px;
      background: #fffaf1;
      color: #765a2d;
      font-size: 12px;
      line-height: 1.55;
    }
    .attention-summary h3 {
      margin: 0 0 8px;
      color: #765a2d;
      font-size: 13px;
    }
    .attention-summary ul { margin: 0; padding-left: 19px; }
    .attention-summary li + li { margin-top: 6px; }
    .attention-note { margin: 9px 0 0; color: #927c5c; font-size: 10px; }

    .form-actions {
      display: flex;
      align-items: center;
      gap: 14px;
      margin-top: 25px;
      padding-top: 20px;
      border-top: 1px solid var(--line);
    }
    button {
      border: 0;
      border-radius: 10px;
      padding: 13px 22px;
      background: var(--teal);
      color: #fff;
      font-size: 13px;
      font-weight: 700;
      cursor: pointer;
      box-shadow: 0 5px 13px rgba(35,135,127,.18);
      transition: .18s ease;
    }
    button:hover { background: var(--teal-dark); transform: translateY(-1px); }
    .action-hint { color: var(--muted); font-size: 11px; line-height: 1.45; }

    .result-card {
      margin-top: 22px;
      padding: 19px 21px;
      border: 1px solid #d9e9e6;
      border-left: 4px solid var(--teal);
      border-radius: 12px;
      background: #f3faf8;
      line-height: 1.6;
    }
    .result-card.error {
      border-color: #f0d9d7;
      border-left-color: var(--danger);
      background: #fff7f6;
    }
    .result-heading {
      margin: 0 0 7px;
      color: var(--navy);
      font-size: 14px;
      font-weight: 750;
    }
    .result-text { color: #40566a; font-size: 13px; }
    .warning-box {
      display: flex;
      gap: 11px;
      margin-top: 22px;
      padding: 14px 16px;
      border: 1px solid #e6eaf0;
      border-radius: 11px;
      background: #f7f9fb;
      color: #697b8c;
      font-size: 11px;
      line-height: 1.6;
    }
    .warning-symbol {
      color: #66869a;
      font-size: 16px;
      font-weight: 700;
    }
    .footnote { margin: 13px 2px 0; color: #91a0ad; font-size: 10px; line-height: 1.5; }

    .shap-card {
      margin-top: 20px;
      padding: 18px 20px;
      border: 1px solid #e1e9ee;
      border-radius: 12px;
      background: #fbfcfd;
    }
    .shap-card h3 { margin: 0; color: var(--navy); font-size: 14px; }
    .shap-intro { margin: 7px 0 16px; color: var(--muted); font-size: 11px; line-height: 1.5; }
    .shap-item { margin-top: 13px; }
    .shap-item-head {
      display: flex; justify-content: space-between; gap: 12px;
      color: #40566a; font-size: 11px; line-height: 1.4;
    }
    .shap-value { flex: 0 0 auto; font-weight: 700; font-variant-numeric: tabular-nums; }
    .shap-track { height: 8px; margin-top: 6px; overflow: hidden; border-radius: 20px; background: #e9eef2; }
    .shap-bar { height: 100%; border-radius: 20px; }
    .shap-bar.supports { background: #23877f; }
    .shap-bar.opposes { background: #d69a45; }
    .shap-direction { margin-top: 4px; color: #8493a0; font-size: 10px; }
    .shap-note { margin: 12px 0 0; color: #718294; font-size: 10px; line-height: 1.55; }

    .info-card {
      margin-top: 22px;
      padding: 20px 22px;
      border: 1px solid #e1e9ee;
      border-radius: 12px;
      background: #ffffff;
    }
    .info-card h3 { margin: 0; color: var(--navy); font-size: 15px; }
    .info-intro { margin: 7px 0 15px; color: var(--muted); font-size: 11px; line-height: 1.5; }
    .info-block + .info-block { margin-top: 13px; padding-top: 12px; border-top: 1px solid var(--line); }
    .info-block h4 { margin: 0 0 5px; color: #35766f; font-size: 12px; }
    .info-block p { margin: 0; color: #526779; font-size: 11px; line-height: 1.6; }
    .info-disclaimer { margin: 15px 0 0; color: #8493a0; font-size: 10px; line-height: 1.5; }


    @media (max-width: 850px) {
      .app-shell { grid-template-columns: 220px minmax(0,1fr); }
      .main-area { padding: 24px 20px 35px; }
      .system-label { display: none; }
    }
    @media (max-width: 620px) {
      .app-shell { display: block; }
      .sidebar { min-height: auto; padding: 17px; }
      .brand { padding-bottom: 16px; }
      .nav-heading { margin-top: 17px; }
      .nav-list { grid-template-columns: repeat(2, minmax(0,1fr)); }
      .nav-item { font-size: 11px; padding: 9px; }
      .sidebar-bottom { margin-top: 15px; padding-top: 12px; }
      .main-area { padding: 23px 14px 30px; }
      .fields { grid-template-columns: 1fr; gap: 14px; }
      .home-grid { grid-template-columns: 1fr; }
      .section-head { align-items: center; }
      .form-actions { align-items: flex-start; flex-direction: column; }
      button { width: 100%; }
    }

    /* Варіант 1: медичний teal + теплий білий */
    :root {
      color-scheme: light;
      --navy: #203B43;
      --navy-deep: #E8F0EE;
      --teal: #267D70;
      --teal-dark: #1E665C;
      --bg: #F7F8F5;
      --surface: #FFFFFF;
      --surface-soft: #EEF4F1;
      --text: #263B3D;
      --muted: #5F7473;
      --line: #D7E2DE;
      --success: #347B55;
      --warning: #A86B22;
      --danger: #B84F49;
      --shadow: 0 6px 20px rgba(32,59,67,.07);
    }
    body { background: var(--bg); color: var(--text); }
    .sidebar {
      background: #EEF3F0;
      border-right: 1px solid #D7E2DE;
    }
    .brand {
      border-bottom-color: #D3DFDA;
      color: #203B43;
    }
    .brand-name { color: #203B43 !important; }
    .brand-mark, .home .mark {
      background: #267D70;
      color: #FFFFFF;
      box-shadow: 0 4px 12px rgba(38,125,112,.20);
    }
    .brand-caption, .sidebar-bottom { color: #5F7473; }
    .nav-heading { color: #536D69; }
    .nav-item { color: #294449; }
    .nav-item:hover {
      background: #E1ECE7;
      color: #203B43;
    }
    .nav-item.active {
      background: #D5E9E2;
      border-color: #A9CFC1;
      color: #1D5149 !important;
      font-weight: 650;
      box-shadow: inset 3px 0 #267D70;
    }
    .nav-icon { background: #DCECE6; color: #1E665C; }
    .online-dot { background: #398B61; box-shadow: 0 0 0 4px rgba(57,139,97,.12); }
    .eyebrow, .home .eyebrow { color: #267D70; }
    h1, h2, .patient-card-panel h3, .shap-card h3, .info-card h3,
    .result-heading, .home-card h2 { color: #203B43; }
    .system-label {
      border-color: #C7DED5;
      background: #E7F2ED;
      color: #1E665C;
    }
    .content-card, .home-card, .info-card, .shap-card {
      background: #FFFFFF;
      border-color: #D7E2DE;
      box-shadow: var(--shadow);
    }
    .section-head, .form-actions, .info-block + .info-block {
      border-color: #D7E2DE;
    }
    .section-note, .subtitle, .patient-card-panel p, .home-card p,
    .home-intro p, .info-intro, .info-block p, .shap-intro,
    .shap-direction, .shap-note, .action-hint { color: #5F7473; }
    .patient-card-panel {
      margin-top: 25px;
      padding: 18px 19px;
      border: 1px solid #CFE2DA;
      border-radius: 13px;
      background: #F0F6F2;
    }
    .patient-card-panel h3 { font-size: 14px; letter-spacing: .1px; }
    .patient-card-panel p { max-width: 920px; }
    .patient-card-controls select,
    input[type=number] {
      border-color: #C5D5CF;
      background: #FFFFFF;
      color: #263B3D;
    }
    .patient-card-controls select:focus,
    input[type=number]:focus {
      border-color: #3B9283;
      background: #FFFFFF;
      box-shadow: 0 0 0 3px rgba(38,125,112,.14);
    }
    input[type=number]:hover { border-color: #77A99B; }
    .field-label, .shap-item-head { color: #294449; }
    .field-meta { color: #657C79; }
    .field-unit, .info-block h4 { color: #267D70; }
    .field-count { background: #E3F0EA; color: #1E665C; }
    .radio-option {
      border-color: #C5D5CF;
      background: #FFFFFF;
      color: #294449;
    }
    .radio-option:has(input:checked) {
      border-color: #65A595;
      background: #E5F2ED;
      color: #1D5149;
    }
    .radio-option input { accent-color: #267D70; }
    .patient-card-status { color: #347B55; }
    .patient-card-error { color: #B84F49; }
    button {
      background: #267D70;
      color: #FFFFFF;
      box-shadow: 0 3px 10px rgba(38,125,112,.18);
    }
    button:hover { background: #1E665C; }
    .home-icon { background: #DCECE6; color: #1E665C; }
    .home-link { color: #1E665C; }
    .home-card:hover { border-color: #79B3A3; }
    .home-intro {
      border-color: #D1E3DB;
      background: linear-gradient(135deg,#F0F6F2 0%,#F7F8F5 100%);
    }
    .attention-summary {
      border-color: #E8D3AE;
      border-left-color: #D18A35;
      background: #FFF8EC;
      color: #76552B;
    }
    .attention-summary h3 { color: #76552B; }
    .attention-note { color: #8B704C; }
    .field-warning { color: #98621D; }
    .field-label.attention input {
      border-color: #D18A35;
      background: #FFF8EC;
      box-shadow: 0 0 0 2px rgba(209,138,53,.12);
    }
    .result-card {
      border-color: #C9E0D0;
      border-left-color: #398B61;
      background: #EFF7F1;
    }
    .result-card.error {
      border-color: #EACCC9;
      border-left-color: #C45E57;
      background: #FFF3F1;
    }
    .result-text { color: #294449; }
    .warning-box {
      border-color: #D7E2DE;
      background: #F1F5F3;
      color: #536D69;
    }
    .warning-symbol { color: #267D70; }
    .shap-track { background: #E1E9E5; }
    .shap-bar.supports { background: #398B61; }
    .shap-bar.opposes { background: #D18A35; }
    .info-card { background: #FFFFFF; }
    .footnote, .info-disclaimer { color: #657C79; }
    input[type=number]:out-of-range,
    input[type=number].invalid-field {
      border-color: #C45E57 !important;
      background: #FFF3F1 !important;
    }
    .validation-message { color: #B84F49; }

    /* На головній сторінці кожен напрям має власний, але узгоджений акцент. */
    .home-card:nth-child(1) .home-icon { background:#E4EEF9; color:#426D9A; }
    .home-card:nth-child(2) .home-icon { background:#FBECE5; color:#B96C4A; }
    .home-card:nth-child(3) .home-icon { background:#EEEAF8; color:#7963A8; }
    .home-card:nth-child(4) .home-icon { background:#E5F0E8; color:#43815B; }

    @media (max-width: 620px) {
      .patient-card-controls { align-items: stretch; }
      .patient-card-controls select { flex-basis: 100%; }
    }
    @media print {
      body, .app-shell, .main-area, .content-card, .home-card, .info-card,
      .shap-card, .patient-card-panel {
        background: #FFFFFF !important;
        color: #000000 !important;
        box-shadow: none !important;
      }
      .sidebar { background: #F2F5F3 !important; }
      button { box-shadow: none !important; }
    }

  </style>
</head>
<body>
<div class="app-shell">

  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">+</div>
      <div>
        <div class="brand-name">Health Assistant</div>
        <span class="brand-caption">Medical support system</span>
      </div>
    </div>

    <a href="/" class="nav-item">
      <span class="nav-icon">⌂</span><span>Головна сторінка</span>
    </a>
    <p class="nav-heading">МОДУЛІ ОЦІНЮВАННЯ</p>
    <nav class="nav-list">
      {% for key, item in diseases.items() %}
        <a href="/?disease={{ key }}"
           class="nav-item {% if key == selected %}active{% endif %}">
          <span class="nav-icon">
            {% if key == 'diabetes' %}◈
            {% elif key == 'heart' %}♡
            {% elif key == 'parkinsons' %}⌁
            {% elif key == 'breast' %}✚
            {% endif %}
          </span>
          <span>{{ item.title }}</span>
        </a>
      {% endfor %}
    </nav>

    <div class="sidebar-bottom">
      <span class="online-dot"></span>Система готова до роботи
      <div>Інтелектуальна система підтримки оцінювання</div>
    </div>
  </aside>

  <main class="main-area">
    <div class="topbar">
      <div>
        <p class="eyebrow">Медична система підтримки прийняття рішень</p>
        <h1>{{ diseases[selected].title }}</h1>
        <p class="subtitle">Введіть параметри та запустіть оцінювання за допомогою моделі машинного навчання.</p>
      </div>
      <div class="system-label">● Навчальна демонстраційна система</div>
    </div>

    <section class="content-card">
      <div class="section-head">
        <div>
          <h2>Параметри оцінювання</h2>
          <p class="section-note">Заповніть усі поля вручну або завантажте демонстраційну картку пацієнта нижче.</p>
        </div>
        <span class="field-count">{{ diseases[selected].fields|length }} параметрів</span>
      </div>

      {% if model_error %}
        <div class="result-card error">
          <p class="result-heading">Не вдалося завантажити модель</p>
          <div class="result-text">{{ model_error }} Переконайтеся, що файл моделі лежить в одній папці з app.py.</div>
        </div>
      {% endif %}

      <form method="post" action="/predict">
        <input type="hidden" name="disease" value="{{ selected }}">

        <div class="fields">
          {% for field in diseases[selected].fields %}
            <label class="field-label {% if field[0] in attention %}attention{% endif %}">
              {{ field[1] }}
              {% if field[0] in field_help %}
                <span class="field-meta">{{ field_help[field[0]][0] }}</span>
                <span class="field-unit">{{ field_help[field[0]][1] }}</span>
              {% endif %}
              {% if field[0] in binary_fields[selected] %}
                <div class="radio-options" data-field="{{ field[0] }}">
                  {% if field[0] in ['Sex', 'sex'] %}
                    <label class="radio-option"><input type="radio" name="{{ field[0] }}" value="{{ 0 if (selected == 'diabetes') else 0 }}" required {% if form_values.get(field[0], field[5]|string)|string == '0' %}checked{% endif %}>Жінка</label>
                    <label class="radio-option"><input type="radio" name="{{ field[0] }}" value="1" required {% if form_values.get(field[0], field[5]|string)|string == '1' %}checked{% endif %}>Чоловік</label>
                  {% else %}
                    <label class="radio-option"><input type="radio" name="{{ field[0] }}" value="1" required {% if form_values.get(field[0], field[5]|string)|string == '1' %}checked{% endif %}>Так</label>
                    <label class="radio-option"><input type="radio" name="{{ field[0] }}" value="0" required {% if form_values.get(field[0], field[5]|string)|string == '0' %}checked{% endif %}>Ні</label>
                  {% endif %}
                </div>
              {% else %}
                <input type="number" step="{{ '1' if field[0] in integer_fields[selected] else 'any' }}" name="{{ field[0] }}" required
                  {% if field[3] is not none %}min="{{ field[3] }}"{% endif %}
                  {% if field[4] is not none %}max="{{ field[4] }}"{% endif %}
                  value="{{ form_values.get(field[0], '') }}" inputmode="decimal">
              {% endif %}
              <span class="validation-message" aria-live="polite"></span>
              {% if field[0] in attention %}
                <span class="field-warning">{{ attention[field[0]] }}</span>
              {% endif %}
            </label>
          {% endfor %}
        </div>

        <div class="patient-card-panel">
          <h3>Завантажити демонстраційну картку пацієнта</h3>
          <p>Оберіть заздалегідь підготовлений зразок із контрольної частини набору даних, щоб автоматично заповнити всі поля. Після завантаження значення можна змінювати вручну. Це демонстраційні записи без персональних даних; мітка класу з набору даних не є діагнозом.</p>
          {% if patient_cards %}
            <div class="patient-card-controls">
              <select id="patient-card-select" aria-label="Оберіть демонстраційну картку">
                <option value="">Оберіть картку</option>
                {% for card in patient_cards %}
                  <option value="{{ card.id }}">{{ card.label }}</option>
                {% endfor %}
              </select>
              <button type="button" id="load-patient-card">Завантажити картку</button>
            </div>
            <div class="patient-card-status" id="patient-card-status" aria-live="polite"></div>
          {% else %}
            <p class="patient-card-status patient-card-error">
              Демонстраційні картки недоступні. Перевірте наявність папки patient_cards та JSON-файлу для цього напряму поруч із app.py.
              {% if patient_card_error %} {{ patient_card_error }}{% endif %}
            </p>
          {% endif %}
        </div>
        <div class="form-actions">
          <button type="submit">Провести оцінювання&nbsp; →</button>
          <span class="action-hint">Перевірте введені значення перед запуском моделі.</span>
        </div>
      </form>

      {% if attention %}
        <div class="attention-summary">
          <h3>Показники, що потребують уваги</h3>
          <ul>
            {% for key, message in attention.items() %}
              <li><b>{{ key }}</b>: {{ message }}</li>
            {% endfor %}
          </ul>
          <p class="attention-note">Позначки є довідковими орієнтирами або відображають введені фактори з датасету. Вони не є діагнозом і не визначають прогноз моделі самостійно.</p>
        </div>
      {% endif %}

      {% if result %}
        <div class="result-card {{ 'error' if result_error else '' }}">
          <p class="result-heading">{{ result_title }}</p>
          <div class="result-text">{{ result }}</div>
        </div>
      {% endif %}

      {% if result and not result_error %}
        <div class="shap-card">
          <h3>Пояснення результату</h3>
          <p class="shap-intro">
            Показано до 8 параметрів із найбільшим внеском у прогноз моделі.
          </p>
          {% if shap_data %}
            {% for item in shap_data %}
              <div class="shap-item">
                <div class="shap-item-head">
                  <span>{{ item.label }}</span>
                  <span class="shap-value">{{ item.value_text }}</span>
                </div>
                <div class="shap-track">
                  <div class="shap-bar {{ 'supports' if item.supports else 'opposes' }}"
                       style="width: {{ item.width }}%;"></div>
                </div>
                <div class="shap-direction">{{ item.direction }}</div>
              </div>
            {% endfor %}
          {% endif %}
          {% if shap_note %}
            <p class="shap-note">{{ shap_note }}</p>
          {% endif %}
        </div>
      {% endif %}

      <section class="info-card">
        <h3>Довідкова інформація про захворювання</h3>
        <p class="info-intro">Короткі відомості про захворювання, його можливі прояви та фактори ризику.</p>
        <div class="info-block">
          <h4>Загальна характеристика</h4>
          <p>{{ disease_info.description }}</p>
        </div>
        <div class="info-block">
          <h4>Можливі прояви</h4>
          <p>{{ disease_info.symptoms }}</p>
        </div>
        <div class="info-block">
          <h4>Фактори ризику</h4>
          <p>{{ disease_info.risks }}</p>
        </div>
        <div class="info-block">
          <h4>Профілактика та раннє виявлення</h4>
          <p>{{ disease_info.prevention }}</p>
        </div>
        <div class="info-block">
          <h4>Коли звернутися до лікаря</h4>
          <p>{{ disease_info.care }}</p>
        </div>
        <p class="info-disclaimer">Довідкова інформація має загальний характер, не є індивідуальною медичною рекомендацією та не замінює консультацію лікаря.</p>
      </section>
    </section>

    <div class="warning-box">
      <span class="warning-symbol">ⓘ</span>
      <span><b>Важливо.</b> Система призначена для дослідницької та навчальної демонстрації. Результат моделі є прогнозом класифікатора, а не медичним діагнозом і не замінює консультацію лікаря. Не вводьте реальні персональні медичні дані у демонстраційну систему.</span>
    </div>
    <p class="footnote">Модель повертає клас, передбачений під час навчання. Це не клінічно підтверджена оцінка ризику.</p>
  </main>
</div>
<script>
(() => {
  const form = document.querySelector('form[action="/predict"]');
  if (!form) return;
  const integerNames = new Set({{ integer_fields[selected]|list|tojson }});
  const binaryNames = new Set({{ binary_fields[selected]|list|tojson }});
  const nonnegativeNames = new Set({{ nonnegative_fields[selected]|list|tojson }});
  const limits = {{ field_limits[selected]|tojson }};

  function validateField(name) {
    const radioGroup = form.querySelector('.radio-options[data-field="' + CSS.escape(name) + '"]');
    const input = form.querySelector('input[type="number"][name="' + CSS.escape(name) + '"]');
    const message = (radioGroup || input)?.parentElement.querySelector('.validation-message');
    let error = '';
    if (radioGroup) {
      const checked = radioGroup.querySelector('input:checked');
      if (!checked) error = 'Оберіть один із варіантів.';
      radioGroup.classList.toggle('invalid-field', !!error);
    } else if (input) {
      const raw = input.value.trim().replace(',', '.');
      if (!raw) error = 'Заповніть це поле.';
      else if (!Number.isFinite(Number(raw))) error = 'Введіть числове значення.';
      else {
        const value = Number(raw);
        const lim = limits[name] || {};
        if (lim.min !== null && lim.min !== undefined && value < lim.min) error = 'Мінімальне допустиме значення: ' + lim.min + '.';
        else if (lim.max !== null && lim.max !== undefined && value > lim.max) error = 'Максимальне допустиме значення: ' + lim.max + '.';
        else if (integerNames.has(name) && !Number.isInteger(value)) error = 'Потрібно ввести ціле число.';
        else if (binaryNames.has(name) && ![0,1].includes(value)) error = 'Допустимі лише 0 або 1.';
        else if (nonnegativeNames.has(name) && value < 0) error = 'Від’ємні значення не допускаються.';
      }
      input.classList.toggle('invalid-field', !!error);
    }
    if (message) {
      message.textContent = error;
      message.classList.toggle('visible', !!error);
    }
    return !error;
  }

  const patientCards = {{ patient_cards|tojson }};
  const cardSelect = document.getElementById('patient-card-select');
  const loadCardButton = document.getElementById('load-patient-card');
  const cardStatus = document.getElementById('patient-card-status');

  if (cardSelect && loadCardButton) {
    loadCardButton.addEventListener('click', () => {
      const selectedCard = patientCards.find(card => card.id === cardSelect.value);
      if (!selectedCard) {
        cardStatus.textContent = 'Спочатку оберіть картку зі списку.';
        return;
      }

      Object.entries(selectedCard.values).forEach(([name, value]) => {
        const radioGroup = form.querySelectorAll('input[type="radio"][name="' + CSS.escape(name) + '"]');
        if (radioGroup.length) {
          radioGroup.forEach(radio => {
            radio.checked = String(radio.value) === String(value);
          });
          validateField(name);
        } else {
          const input = form.querySelector('input[type="number"][name="' + CSS.escape(name) + '"]');
          if (input) {
            input.value = value;
            validateField(name);
          }
        }
      });

      cardStatus.textContent = 'Картку завантажено. Перевірте значення та натисніть «Провести оцінювання».';
    });
  }

  form.querySelectorAll('input[type="number"]').forEach(input => {
    input.addEventListener('input', () => validateField(input.name));
    input.addEventListener('blur', () => validateField(input.name));
  });
  form.querySelectorAll('input[type="radio"]').forEach(input => {
    input.addEventListener('change', () => validateField(input.name));
  });
  form.addEventListener('submit', event => {
    const names = [...new Set([...form.querySelectorAll('input[name]')].map(el => el.name).filter(n => n !== 'disease'))];
    const valid = names.map(validateField).every(Boolean);
    if (!valid) {
      event.preventDefault();
      form.querySelector('.invalid-field')?.scrollIntoView({behavior:'smooth', block:'center'});
    }
  });
})();
</script>
</body>
</html>
"""


HOME_PAGE = r"""
<!doctype html>
<html lang="uk">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Health Assistant — Головна</title>
<style>
:root{--navy:#17354f;--teal:#23877f;--bg:#f3f6f9;--text:#203447;--muted:#718294;--line:#e2e9ef}
*{box-sizing:border-box}body{margin:0;font-family:Inter,"Segoe UI",Arial,sans-serif;background:var(--bg);color:var(--text)}
.shell{max-width:1120px;margin:0 auto;padding:34px 26px 50px}
.header{display:flex;align-items:center;gap:14px;margin-bottom:38px}
.mark{width:48px;height:48px;border-radius:14px;background:#2d8c84;color:#fff;display:grid;place-items:center;font-size:28px;font-weight:700}
.brand{font-weight:750;color:var(--navy);font-size:18px}.caption{margin-top:4px;color:var(--muted);font-size:10px;letter-spacing:1px;text-transform:uppercase}
.eyebrow{color:#176b65;font-size:10px;font-weight:800;letter-spacing:1.4px;text-transform:uppercase;margin:0 0 10px}
h1{margin:0;color:var(--navy);font-size:clamp(27px,4vw,38px);line-height:1.2}
.intro{max-width:760px;color:var(--muted);font-size:14px;line-height:1.7;margin:13px 0 0}
.section-title{margin:34px 0 6px;color:var(--navy);font-size:19px}.section-note{margin:0;color:var(--muted);font-size:12px}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:17px;margin-top:21px}
.card{display:block;padding:23px;border:1px solid var(--line);border-radius:15px;background:#fff;text-decoration:none;color:inherit;transition:.18s}
.card:hover{border-color:#8bc5bd;box-shadow:0 8px 28px rgba(25,52,75,.07);transform:translateY(-2px)}
.icon{width:44px;height:44px;border-radius:12px;background:#edf6f5;color:#267d75;display:grid;place-items:center;font-size:23px}
h2{margin:15px 0 7px;color:var(--navy);font-size:17px}.card p{margin:0;color:var(--muted);font-size:12px;line-height:1.6}
.link{display:inline-block;margin-top:17px;color:#176b65;font-size:12px;font-weight:750}
.notice{margin-top:26px;padding:16px 18px;border:1px solid #e2e9ef;border-radius:12px;background:#fff;color:#718294;font-size:11px;line-height:1.65}
@media(max-width:650px){.shell{padding:25px 16px 35px}.grid{grid-template-columns:1fr}.header{margin-bottom:28px}}

:root{color-scheme:light;--navy:#203B43;--teal:#267D70;--bg:#F7F8F5;--text:#263B3D;--muted:#5F7473;--line:#D7E2DE}
body{background:var(--bg);color:var(--text)}
.shell{max-width:1120px}
.mark{background:#267D70;color:#fff;box-shadow:0 4px 12px rgba(38,125,112,.20)}
.brand{color:#203B43}.caption{color:#5F7473}
h1,.section-title,h2{color:#203B43}
.eyebrow{color:#267D70}
.intro,.section-note{color:#5F7473}
.card{background:#fff;border-color:#D7E2DE;color:var(--text);box-shadow:0 6px 20px rgba(32,59,67,.07)}
.card:hover{border-color:#79B3A3;box-shadow:0 8px 24px rgba(32,59,67,.10)}
.icon{background:#DCECE6;color:#1E665C}
.card:nth-child(1) .icon{background:#E4EEF9;color:#426D9A}
.card:nth-child(2) .icon{background:#FBECE5;color:#B96C4A}
.card:nth-child(3) .icon{background:#EEEAF8;color:#7963A8}
.card:nth-child(4) .icon{background:#E5F0E8;color:#43815B}
.card p{color:#5F7473}.link{color:#1E665C}
.notice{border-color:#D7E2DE;background:#fff;color:#5F7473}

</style>
</head>
<body><main class="shell">
<header class="header"><div class="mark">+</div><div><div class="brand">Health Assistant</div><div class="caption">Medical support system</div></div></header>
<p class="eyebrow">Інтелектуальна система підтримки медичного супроводу</p>
<h1>Оберіть напрям оцінювання</h1>
<p class="intro">Система використовує моделі машинного навчання для класифікації введених структурованих медичних показників за одним із чотирьох напрямів. Оберіть потрібний модуль, щоб перейти до форми введення даних.</p>
<h2 class="section-title">Доступні модулі</h2><p class="section-note">Кожен модуль має власний набір параметрів та модель класифікації.</p>
<section class="grid">
<a class="card" href="/?disease=diabetes"><div class="icon">◈</div><h2>Цукровий діабет</h2><p>Оцінювання за показниками здоров'я, способом життя та демографічними категоріями.</p><span class="link">Перейти до оцінювання →</span></a>
<a class="card" href="/?disease=heart"><div class="icon">♡</div><h2>Серцево-судинні захворювання</h2><p>Оцінювання за клінічними показниками, характеристиками серцевої діяльності та результатами обстежень.</p><span class="link">Перейти до оцінювання →</span></a>
<a class="card" href="/?disease=parkinsons"><div class="icon">⌁</div><h2>Хвороба Паркінсона</h2><p>Оцінювання за акустичними та нелінійними характеристиками голосового сигналу.</p><span class="link">Перейти до оцінювання →</span></a>
<a class="card" href="/?disease=breast"><div class="icon">✚</div><h2>Рак молочної залози</h2><p>Класифікація зразка за морфологічними характеристиками клітинних ядер.</p><span class="link">Перейти до оцінювання →</span></a>
</section>
<div class="notice"><b>Важливо.</b> Система призначена для дослідницької та навчальної демонстрації. Результат моделі є прогнозом класифікатора, а не медичним діагнозом і не замінює консультацію лікаря. Не вводьте реальні персональні медичні дані у демонстраційну систему.</div>
</main></body></html>
"""


@app.route("/", methods=["GET"])
def index():
    requested = request.args.get("disease")
    if requested is None:
        return render_template_string(HOME_PAGE)
    selected = requested if requested in DISEASES else "diabetes"
    return render_template_string(
        PAGE, diseases=DISEASES, selected=selected,
        disease_info=DISEASE_INFO[selected], field_help=FIELD_HELP,
        integer_fields=INTEGER_FIELDS, binary_fields=BINARY_FIELDS,
        nonnegative_fields=NONNEGATIVE_FIELDS,
        field_limits={key: {name: {"min": bounds[0], "max": bounds[1]} for name, bounds in FIELD_LIMITS[key].items()} for key in FIELD_LIMITS},
        patient_cards=DEMO_PATIENT_CARDS.get(selected, []),
        patient_card_error=DEMO_CARD_ERRORS.get(selected),
        model_error=model_errors.get(DISEASES[selected]["model_key"]),
        result=None, result_title=None, result_error=False,
        form_values={}, attention={}, shap_data=None, shap_note=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    selected = request.form.get("disease", "diabetes")
    if selected not in DISEASES:
        selected = "diabetes"

    disease = DISEASES[selected]
    model_key = disease["model_key"]
    form_values = {
        field[0]: request.form.get(field[0], "").strip()
        for field in disease["fields"]
    }
    parsed_values = {}
    result = None
    result_title = None
    result_error = False
    shap_data = None
    shap_note = None

    if model_key not in models:
        result = "Перевірте наявність відповідного .sav-файлу."
        result_title = "Помилка завантаження моделі"
        result_error = True
    else:
        try:
            values = []
            for name, label, _, minimum, maximum, default in disease["fields"]:
                raw = form_values.get(name, "").replace(",", ".")
                if not raw:
                    raise ValueError(f"Поле «{label}» не заповнене.")
                value = float(raw)
                if not np.isfinite(value):
                    raise ValueError(f"Поле «{label}» має містити скінченне число.")
                if minimum is not None and value < minimum:
                    raise ValueError(f"Значення поля «{label}» не може бути меншим за {minimum}.")
                if maximum is not None and value > maximum:
                    raise ValueError(f"Значення поля «{label}» не може бути більшим за {maximum}.")
                if name in INTEGER_FIELDS[selected] and not value.is_integer():
                    raise ValueError(f"Поле «{label}» має містити ціле число.")
                if name in BINARY_FIELDS[selected] and value not in (0, 1):
                    raise ValueError(f"Поле «{label}» має приймати лише 0 або 1.")
                if name in NONNEGATIVE_FIELDS[selected] and value < 0:
                    raise ValueError(f"Поле «{label}» не може бути від'ємним.")
                if name in FIELD_LIMITS[selected]:
                    lower, upper = FIELD_LIMITS[selected][name]
                    if lower is not None and value < lower:
                        raise ValueError(f"Поле «{label}» має бути не меншим за {lower}.")
                    if upper is not None and value > upper:
                        raise ValueError(f"Поле «{label}» має бути не більшим за {upper}.")
                values.append(value)
                parsed_values[name] = value

            if selected == "parkinsons":
                fo = parsed_values["MDVP:Fo(Hz)"]
                fhi = parsed_values["MDVP:Fhi(Hz)"]
                flo = parsed_values["MDVP:Flo(Hz)"]
                if fhi < fo or fo < flo:
                    raise ValueError("Перевірте частоти голосу: очікується Fhi ≥ Fo ≥ Flo.")

            expected = EXPECTED_COUNTS[selected]
            if len(values) != expected:
                raise ValueError(f"Для цієї моделі потрібно {expected} параметрів, отримано {len(values)}.")

            # Модель навчається на масиві ознак у визначеному ноутбуком порядку.
            input_array = np.asarray(values, dtype=float).reshape(1, -1)
            prediction = models[model_key].predict(input_array)[0]
            prediction = int(prediction)

            result = disease["positive_text"] if prediction == disease["positive"] else disease["negative_text"]
            result_title = "Результат прогнозування"
            shap_data, shap_note = explain_prediction(selected, values, prediction)

        except Exception as exc:
            result = str(exc)
            result_title = "Перевірте введені дані"
            result_error = True

    attention = get_attention_flags(selected, form_values)

    return render_template_string(
        PAGE, diseases=DISEASES, selected=selected,
        disease_info=DISEASE_INFO[selected], field_help=FIELD_HELP,
        integer_fields=INTEGER_FIELDS, binary_fields=BINARY_FIELDS,
        nonnegative_fields=NONNEGATIVE_FIELDS,
        field_limits={key: {name: {"min": bounds[0], "max": bounds[1]} for name, bounds in FIELD_LIMITS[key].items()} for key in FIELD_LIMITS},
        patient_cards=DEMO_PATIENT_CARDS.get(selected, []),
        patient_card_error=DEMO_CARD_ERRORS.get(selected),
        model_error=model_errors.get(model_key), result=result,
        result_title=result_title, result_error=result_error,
        form_values=form_values, attention=attention,
        shap_data=shap_data, shap_note=shap_note
    )


def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000/")


if __name__ == "__main__":
    threading.Timer(1.2, open_browser).start()
    app.run(host="127.0.0.1", port=5000, debug=False)
