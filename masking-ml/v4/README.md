# V4: Деконфаундинг признаков, калибровка и генерация правил `masking_rules`

Модуль **V4** устраняет выявленные в `v2`–`v3` ограничения как в чистой ML-модели по метаданным столбца, так и в гибридном рекомендательном модуле с требованиями владельца политики, а также напрямую генерирует JSONB-параметры и SQL-команды `INSERT INTO security_meta.masking_rules` в соответствии с постановкой курсовой работы (раздел 1.4).

- [Подробные результаты и доверительные интервалы V4](RESULTS.md)
- [Результаты кросс-валидации и калибровки](results/cv_selection.json)
- [Полный протокол оценок на новом тесте и регрессия на V3](results/evaluation.json)

## Что улучшено в V4

1. **Устранение спуриус-корреляции `nullable='?'` (Feature De-confounding).**  
   В обучающей выборке `v2` все 208 публичных примеров из Spider, Greenmask и pgstream имели `nullable='?'`, тогда как `nullable='1'` встречался преимущественно в синтетических примерах класса `nullify` (41 из 77). Из-за one-hot признака `nullable_1` модели `v2`/`v3` ошибочно предсказывали `nullify` для большинства реальных nullable-столбцов из DDL. В `v4_masking.py` признак переведён в физическое ограничение `cannot_nullify = (nullable == '0')`, что устранило смещение между источниками.
2. **Физическая постфильтрация PostgreSQL (`sql_feasible_mask`) и температурная калибровка.**  
   Вероятности модели калибруются температурой $T$ по out-of-fold log-loss и автоматически обнуляют невозможные для схемы PostgreSQL стратегии (`nullify` при `NOT NULL`, строковый `mask` на числовых/датовых типах, 64-символьный hex `hash` в `varchar(<64)`).
3. **Расширенный двуязычный (RU/EN) словарь и режимные взаимодействия (`mode × semantics`).**  
   Добавлены русскоязычные и англоязычные токены предметной области (ФИО, ИНН, СНИЛС, скан/документ, категории/статусы, секреты/пароли) и их явные взаимодействия с режимами `dynamic` и `static`.
4. **Поддержка составного криптографического контракта и полной редакции секретов в `recommend_v4`.**  
   - При одновременном требовании обратимого хранения (`recover_original=True`) и поиска/соединения по равенству (`cross_row_matching=True`) при наличии `ciphertext_destination` и `shared_key_domain` модуль рекомендует `encrypt` с сопутствующим индексом `companion_strategy="hash"` (`pgp_sym_encrypt` + детерминированный `HMAC-SHA256` в общем домене), вместо отказа в `review`.
   - Для столбцов с паролями и секретами (`passwd`, `api_secret`, `пароль`) без раскрытия фрагмента поддерживается полная маска (`pattern: "full_redaction"`).
   - Все некорректные и противоречивые контракты по-прежнему строго отправляются на ручную проверку (`strategy: null`).
5. **Пакетный режим и генерация SQL для `security_meta.masking_rules`.**  
   Команда `suggest` принимает как одиночный столбец, так и список `"columns": [...]`, возвращая откалиброванные вероятности, уверенность (`confidence`), нормированную энтропию (`entropy`), список совместимых альтернатив и готовый `INSERT INTO security_meta.masking_rules` (флаг `--sql`).

## Быстрый запуск

Из папки `masking-ml` (с окружением `v3/requirements.txt`):

```powershell
# Запуск всех 20 unit-тестов (V1 + V2 + V3 + V4)
python -m unittest -v

# Рекомендация в JSON (одиночная или пакетная)
python v4_benchmark.py suggest v4/example_batch_request.json

# Прямая генерация SQL-правил для таблицы security_meta.masking_rules
python v4_benchmark.py suggest v4/example_batch_request.json --sql
```

Для полного воспроизведения обучения, заморозки и оценки в новой папке:

```powershell
python v4_benchmark.py --run v4/reproduction train
python v4_benchmark.py --run v4/reproduction freeze
python v4_benchmark.py --run v4/reproduction evaluate
```
