HEALTH ASSISTANT — Flask

1. Покладіть app.py, start.bat, requirements.txt та чотири .sav-файли в одну папку.
2. Перевірте назви моделей:
   diabetes_model.sav
   heart_disease_model.sav
   parkinsons_model.sav
   breast_cancer_model.sav
3. Встановіть Python 3.10–3.12 (якщо ще не встановлений).
4. Двічі клацніть start.bat. Під час першого запуску встановляться потрібні бібліотеки,
   після чого відкриється браузер за адресою http://127.0.0.1:5000/.
5. Щоб завершити роботу сервера, закрийте чорне консольне вікно.

ВАЖЛИВО:
- Це локальний вебзастосунок. Flask працює у фоновому консольному вікні, але команди вручну вводити не потрібно.
- Не закривайте консольне вікно, поки користуєтеся сайтом.
- Поля мають відповідати порядку ознак, використаному під час навчання моделей.
- У ноутбуці діабету використовується 21 ознака. Перевірте, що порядок X.columns саме такий:
  HighBP, HighChol, CholCheck, BMI, Smoker, Stroke, HeartDiseaseorAttack,
  PhysActivity, Fruits, Veggies, HvyAlcoholConsump, AnyHealthcare,
  NoDocbcCost, GenHlth, MentHlth, PhysHlth, DiffWalk, Sex, Age, Education, Income.
- У Parkinsons використовується стандартний набір 22 ознак без name і status.
- У heart disease — 13 ознак у стандартному порядку з ноутбука.
- Breast cancer — 30 ознак sklearn load_breast_cancer у порядку feature_names.

Це навчальна демонстрація, не медичний пристрій і не засіб діагностики.
