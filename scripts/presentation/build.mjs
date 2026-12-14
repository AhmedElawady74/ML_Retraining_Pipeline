import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import pptxgen from 'pptxgenjs';

const root = fileURLToPath(new URL('../..', import.meta.url));
const reports = path.join(root, 'reports');
const [noDriftRun = 'demo_no_drift', driftRun = 'demo_drift', draftPath] = process.argv.slice(2);
const json = (...parts) => JSON.parse(fs.readFileSync(path.join(reports, ...parts), 'utf8').replace(/^\uFEFF/, ''));
const runJson = (run, name) => json('runs', run, name);
const pptx = new pptxgen();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'ДЗ5, УрФУ';
pptx.title = 'ML-процесс от мониторинга до A/B-теста';
pptx.subject = 'Автоматизация машинного обучения';
pptx.lang = 'ru-RU';

const color = {
  paper: 'FAFBFA', ink: '152937', muted: '435762', accent: '00685C',
  light: 'E9F3F0', rule: 'CDDAD7', white: 'FFFFFF', blue: '51728B',
};
const number = new Intl.NumberFormat('ru-RU');
const decimal = (n, digits = 4) => Number(n).toFixed(digits).replace('.', ',');
const percent = (n) => `${decimal(n * 100, 2)} %`;
const pp = (n, signed = false) => `${signed && n > 0 ? '+' : ''}${decimal(n * 100, 2)} п. п.`;
const pValue = (n) => n === 0 ? '≈ 0' : n < 0.0001 ? n.toExponential(3).replace('.', ',') : decimal(n, 6);
const outPath = draftPath || path.join(root, 'DZ5_Presentation_RU.pptx');
const metricLabels = [
  ['accuracy', 'Accuracy'], ['precision', 'Precision'], ['recall', 'Recall'],
  ['f1', 'F1'], ['roc_auc', 'ROC-AUC'],
];
const names = { lr: 'Logistic Regression', dt: 'Decision Tree', rf: 'Random Forest', lightgbm: 'LightGBM' };

function addText(slide, value, x, y, w, h, options = {}) {
  slide.addText(value, {
    x, y, w, h, margin: 0, fontFace: 'Arial', fontSize: 20,
    color: color.ink, valign: 'mid', ...options,
  });
}

function box(slide, x, y, w, h, fill) {
  slide.addShape(pptx.ShapeType.rect, { x, y, w, h, line: { color: fill, transparency: 100 }, fill: { color: fill } });
}

function bodySlide(title, subtitle, source, cues) {
  const slide = pptx.addSlide();
  slide.background = { color: color.paper };
  addText(slide, title, 0.75, 0.48, 11.85, 0.63, { fontSize: 34, bold: true, objectName: 'Title' });
  addText(slide, subtitle, 0.77, 1.18, 11.8, 0.44, { fontSize: 17, color: color.muted, objectName: 'Subtitle' });
  addText(slide, source, 0.77, 7.03, 11.8, 0.24, { fontSize: 10, color: color.muted, italic: true });
  slide.addNotes([...cues, source]);
  return slide;
}

function table(slide, headers, rows, x, y, colW, rowH = 0.44, fontSize = 16) {
  const header = headers.map((headerText, index) => ({
    text: headerText, options: { color: color.white, fill: color.accent, bold: true, align: index ? 'right' : 'left' },
  }));
  const cells = rows.map((row, i) => row.map((value, j) => ({
    text: String(value), options: { fill: i % 2 ? color.white : color.light, align: j ? 'right' : 'left' },
  })));
  slide.addTable([header, ...cells], {
    x, y, colW, rowH, autoPage: false, margin: [0.07, 0.13, 0.07, 0.13],
    border: { type: 'none' }, fontFace: 'Arial', fontSize, color: color.ink, valign: 'mid',
  });
}

function screenshot(slide, file, x, y, w, h) {
  const image = path.join(root, 'evidence', file);
  if (!fs.existsSync(image)) return false;
  const png = fs.readFileSync(image);
  // The PNG header stores the pixel width and height at bytes 16–23.
  const width = png.readUInt32BE(16);
  const height = png.readUInt32BE(20);
  const scale = Math.min(w / width, h / height);
  const fittedWidth = scale * width;
  const fittedHeight = scale * height;
  slide.addImage({
    path: image, altText: file, w: fittedWidth, h: fittedHeight,
    x: x + (w - fittedWidth) / 2, y: y + (h - fittedHeight) / 2,
  });
  return true;
}

function textBlock(slide, heading, body, x, y, w) {
  addText(slide, heading, x, y, w, 0.32, { fontSize: 19, bold: true });
  addText(slide, body, x, y + 0.42, w, 0.8, { fontSize: 17, color: color.muted, valign: 'top' });
}

function mdTable(headers, rows) {
  const line = (values) => `| ${values.join(' | ')} |`;
  return [line(headers), line(headers.map(() => '---')), ...rows.map(line)].join('\n');
}

const noDrift = runJson(noDriftRun, 'drift.json');
const drift = runJson(driftRun, 'drift.json');
const training = runJson(driftRun, 'training.json');
const validation = runJson(driftRun, 'validation.json');
const registry = runJson(driftRun, 'registry.json');
const baseline = json('baseline.json');
const data = json('data_manifest.json');
const ab = runJson(driftRun, 'ab_results.json');
const decision = runJson(driftRun, 'promotion_decision.json');
const smoke = runJson(driftRun, 'traffic_smoke.json');
const board = training.leaderboard;
const { A, B } = ab.groups;
const { significance, promotion } = ab;
if (noDrift.should_retrain || !drift.should_retrain || !validation.passed || !registry.registered ||
    A.model_version !== registry.baseline_version || B.model_version !== registry.candidate_version ||
    ab.experiment_id !== decision.experiment_id || promotion.promote !== decision.promote) {
  throw new Error('Входные отчёты должны относиться к двум завершённым демонстрационным запускам.');
}
const accuracyDelta = ab.accuracy_difference_b_minus_a;
const interval = ab.accuracy_difference_ci95;
const winner = names[training.best_algorithm] ?? training.best_algorithm;
const testName = significance.test.toLowerCase().includes('fisher') ? 'Точный тест Фишера' : 'Тест χ² Пирсона';
const { A: finalA, B: finalB } = decision.final_stages;
const finalTitle = promotion.promote ? `Модель B версии ${B.model_version} переведена в Production` : `Модель A версии ${A.model_version} остаётся в Production`;
const splitLabels = {
  initial: 'Начальное обучение и эталон', no_drift: 'Контроль без сдвига',
  drift: 'Обучение кандидата', validation: 'Внешняя валидация', ab: 'Итоговый A/B',
};
const splitRows = Object.entries(splitLabels).map(([key, label]) => [label, number.format(data.splits[key].rows)]);
const driftRows = [
  ['Без сдвига', decimal(noDrift.ks_statistic), pValue(noDrift.p_value), 'Пропуск'],
  ['Со сдвигом', decimal(drift.ks_statistic), pValue(drift.p_value), 'Обучение'],
];
const modelRows = [
  [`A, версия ${A.model_version}`, 'Production', finalA],
  [`B, версия ${B.model_version}`, registry.candidate_stage, finalB],
];
const boardRows = board.map((row) => [row.Model, decimal(row.Accuracy), decimal(row['Prec.']), decimal(row.Recall), decimal(row.F1), decimal(row.AUC)]);
const boardsHeaders = ['Алгоритм', 'Accuracy', 'Precision', 'Recall', 'F1', 'ROC-AUC'];
const metricRows = [
  ['Запросы', number.format(A.n), number.format(B.n)],
  ...metricLabels.map(([key, label]) => [label, percent(A[key]), percent(B[key])]),
];
const testSummary = `${testName}, p = ${pValue(significance.p_value)}`;
const { max_f1_drop: f1Drop, max_recall_drop: recallDrop } = decision.criteria;
const trafficRows = smoke.splits.map(({ traffic, counts, binomial_p_value }) => [
  `${traffic.a_percent}/${traffic.b_percent}`, counts.A, counts.B, pValue(binomial_p_value),
]);
const failureLabels = {
  candidate_validation_failed: 'F1 на внешней валидации оказался ниже порога',
  accuracy_not_higher: 'Accuracy модели B не превысила Accuracy модели A',
  accuracy_difference_not_significant: 'Для различия Accuracy не получена статистическая значимость',
  f1_drop_exceeds_tolerance: 'F1 снизился сильнее допустимого',
  recall_drop_exceeds_tolerance: 'Recall снизился сильнее допустимого',
};
const failureReasons = decision.reasons.map((reason) => failureLabels[reason] ?? reason);
const conclusion = promotion.promote
  ? 'Все условия перевода выполнились.'
  : `\n\n${failureReasons.map((reason) => `- ${reason}.`).join('\n')}`;

const cover = pptx.addSlide();
cover.background = { color: color.paper };
box(cover, 0, 0, 0.24, 7.5, color.accent);
addText(cover, 'УрФУ. Автоматизация машинного обучения', 0.83, 0.8, 11.5, 0.36, { fontSize: 16, color: color.accent, bold: true });
addText(cover, 'ML-процесс от мониторинга\nдо A/B-теста', 0.8, 1.72, 11.8, 2.03, { fontSize: 51, bold: true, objectName: 'Title' });
addText(cover, 'Автоматическое переобучение классификатора дохода', 0.85, 4.12, 11.25, 0.52, { fontSize: 23, color: color.muted, objectName: 'Subtitle' });
addText(cover, 'ДЗ5    [Имя и фамилия]', 0.86, 6.3, 10.5, 0.35, { fontSize: 17, color: color.ink });
cover.addNotes(['Цель — проверить, в какой момент система должна переобучить модель и какие результаты оправдывают её замену.']);

let slide = bodySlide('Adult Income и базовая модель', 'Объект прогноза — доход строго выше $50 000 в год', 'Источники — Adult (UCI / OpenML), манифест выборок, валидация модели A', [
  'Положительный класс обозначен 1. Пропуски обрабатывает конвейер. Итоговый A/B-набор используется впервые при HTTP-запросах.',
  'https://archive.ics.uci.edu/dataset/2/adult', 'reports/data_manifest.json и reports/baseline.json',
]);
table(slide, ['Назначение выборки', 'Строк'], splitRows, 0.77, 2.02, [5.1, 1.24], 0.55, 17);
textBlock(slide, 'Логистическая регрессия', 'Заполнение пропусков, масштабирование чисел и кодирование категорий входят в конвейер.', 7.6, 2.06, 4.88);
textBlock(slide, 'Независимая валидация', `Accuracy ${percent(baseline.metrics.accuracy)}\nF1 ${percent(baseline.metrics.f1)}`, 7.6, 3.78, 4.88);

slide = bodySlide('Airflow запускает обучение при сдвиге', `Порог статистики KS по возрасту — ${decimal(drift.threshold, 2)}`, 'Источник — журналы двух запусков Airflow и отчёты KS', [
  'Статистика D измеряет размер сдвига. p-значение учитывает объёмы выборок и приведено отдельно.',
  ...(drift.p_value === 0 ? ['В сценарии со сдвигом p-значение округлилось до нуля в численном расчёте.'] : []),
  `Отдельный резерв содержит 4 000 записей с возрастом от 50 лет и 2 000 с возрастом до 50 лет.`,
  `reports/runs/${noDriftRun}/drift.json и reports/runs/${driftRun}/drift.json`,
]);
table(slide, ['Сценарий', 'KS', 'p (KS)', 'Ветка'], driftRows, 0.77, 1.96, [3, 1.55, 2.25, 4.8], 0.48, 17);
if (!screenshot(slide, 'airflow_no_drift.png', 0.77, 3.6, 5.65, 3.1)) {
  textBlock(slide, 'Сценарий без сдвига', 'Airflow завершил проверку без создания новой версии.', 0.77, 3.72, 5.5);
}
if (!screenshot(slide, 'airflow_retraining.png', 6.62, 3.6, 5.65, 3.1)) {
  textBlock(slide, 'Сценарий со сдвигом', 'Airflow запустил обучение на отдельно отобранных строках.', 6.62, 3.72, 5.5);
}

slide = bodySlide('Сравнение моделей в PyCaret', `Три стратифицированных фолда, критерий выбора F1`, 'Источники — таблица сравнения PyCaret и внешняя валидация', [
  'Автоматическое логирование настроено в setup(log_experiment=True). Результат сравнения получен на обучении кандидата. Для порога используется внешняя выборка.',
  `reports/runs/${driftRun}/leaderboard.csv и validation.json`,
]);
table(slide, boardsHeaders, boardRows, 0.77, 1.96, [4.1, 1.55, 1.55, 1.35, 1.35, 1.8], 0.52, 16);
textBlock(slide, `Выбранная модель — ${winner}`, `Внешняя валидация F1 ${decimal(validation.metrics.f1)} при пороге ${decimal(validation.f1_minimum, 2)}`, 0.77, 4.85, 6.0);
screenshot(slide, 'mlflow_experiments.png', 7.1, 4.69, 5.4, 2.2);

slide = bodySlide('Связь версии с запуском в MLflow', 'adult_income_classifier', 'Источники — MLflow Model Registry и протокол решения', [
  `Исходный запуск A — ${baseline.run_id}. Запуск обучения B — ${registry.training_run_id}.`,
  'При показе откройте ссылку версии на связанный запуск и его параметры.',
]);
table(slide, ['Участник', 'Во время A/B', 'После решения'], modelRows, 0.77, 2.0, [2.26, 2.1, 2.1], 0.6, 16);
textBlock(slide, 'Конвейеры с обработкой признаков', 'Flask загружает артефакты из реестра по точным номерам версий.', 0.77, 4.18, 5.85);
if (screenshot(slide, 'mlflow_registry_staging.png', 7.55, 2.45, 4.95, 3.88)) {
  addText(slide, 'Стадии до решения', 7.55, 2.04, 4.95, 0.33, { fontSize: 17, bold: true });
} else if (screenshot(slide, 'mlflow_registry.png', 7.55, 2.45, 4.95, 3.88)) {
  addText(slide, 'Стадии в MLflow', 7.55, 2.04, 4.95, 0.33, { fontSize: 17, bold: true });
}

slide = bodySlide('A/B через Flask', `Офлайн-повтор ${number.format(A.n + B.n)} запросов при фиксированном распределении 50/50`, 'Источники — HTTP-журнал и файл итоговой оценки', [
  'Покажите отдельную проверку распределений 50/50 и 70/30. В официальный опыт входят только запросы фиксированного эксперимента.',
  'reports/ab_results.json',
]);
textBlock(slide, '1. Передать признаки по HTTP', 'Скрипт передаёт записи Adult из отложенной выборки в POST /predict.', 0.77, 2.02, 5.5);
textBlock(slide, '2. Назначить группу по хешу', `Flask выбрал A для ${number.format(A.n)} и B для ${number.format(B.n)} запросов.`, 0.77, 3.44, 5.5);
textBlock(slide, '3. Сопоставить результаты с метками', 'Прогноз и истинная метка соединяются по request_id после HTTP-ответа.', 0.77, 4.86, 5.5);
screenshot(slide, 'flask_traffic_predictions.png', 6.55, 2.02, 5.95, 4.15);
const observedTraffic = smoke.splits.map(({ traffic, counts }) => `${traffic.a_percent}/${traffic.b_percent} (${counts.A} A и ${counts.B} B)`).join(', ');
addText(slide, `Проверка трафика по HTTP. ${observedTraffic}`, 0.77, 6.32, 11.6, 0.37, { fontSize: 16, color: color.muted });

slide = bodySlide('Качество и значимость различий', `${testSummary} при α = ${decimal(significance.alpha, 2)}`, 'Источник — метрики и статистический тест на отложенной выборке', [
  'Нулевая гипотеза — одинаковая вероятность верного ответа. ROC-AUC рассчитан по вероятности положительного класса.',
  `Accuracy B − A составляет ${pp(accuracyDelta, true)}. Доверительный интервал ${pp(interval.low)} до ${pp(interval.high)}.`,
  'reports/ab_results.json',
]);
table(slide, ['Показатель', `A, v${A.model_version}`, `B, v${B.model_version}`], metricRows, 0.77, 1.95, [2.35, 1.43, 1.43], 0.48, 16);
slide.addChart(pptx.ChartType.bar, [
  { name: `A, v${A.model_version}`, labels: ['Accuracy', 'Recall'], values: [A.accuracy, A.recall] },
  { name: `B, v${B.model_version}`, labels: ['Accuracy', 'Recall'], values: [B.accuracy, B.recall] },
], {
  x: 6.43, y: 1.95, w: 5.86, h: 3.77, barDir: 'col', barGrouping: 'clustered',
  chartColors: [color.blue, color.accent], showLegend: true, legendPos: 't',
  showValue: false, valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25,
  valAxisLabelFormatCode: '0%', valAxisLabelFontFace: 'Arial', valAxisLabelFontSize: 12,
  catAxisLabelFontFace: 'Arial', catAxisLabelFontSize: 14, legendFontFace: 'Arial', legendFontSize: 12,
  valGridLine: { color: color.rule, width: 0.5 },
});
addText(slide, `Разница Accuracy (B − A) ${pp(accuracyDelta, true)}`, 0.77, 5.76, 11.75, 0.43, { fontSize: 21, bold: true, color: color.accent });
addText(slide, `95% ДИ от ${pp(interval.low)} до ${pp(interval.high)}`, 0.77, 6.2, 11.75, 0.34, { fontSize: 16, color: color.muted });

slide = bodySlide('Решение о Production', 'Условия замены модели заданы до итогового опыта', 'Источники — итоговый A/B-отчёт и протокол решения', [
  'Для перевода нужны все условия одновременно. Результат характеризует проверенные модели и записи Adult Income.',
  'reports/ab_results.json и reports/promotion_decision.json',
]);
box(slide, 0.77, 1.98, 11.77, 1.08, color.light);
addText(slide, finalTitle, 1.03, 2.14, 11.29, 0.69, { fontSize: 29, bold: true, color: color.accent });
textBlock(slide, 'Критерии перевода', `Валидация F1, рост Accuracy при p < ${decimal(significance.alpha, 2)}, допуск F1 ${pp(f1Drop)} и Recall ${pp(recallDrop)}`, 0.77, 3.53, 5.6);
textBlock(slide, 'Границы вывода', 'Результаты относятся к отложенным строкам Adult Income. Для оценки конверсии нужны данные о поведении клиентов.', 6.92, 3.53, 5.55);
const decisionLine = promotion.promote
  ? `Условия выполнены. Разница Accuracy ${pp(accuracyDelta, true)} при p = ${pValue(significance.p_value)}.`
  : `${failureReasons.join('. ')}.`;
addText(slide, decisionLine, 0.77, 5.31, 11.75, 1.07, { fontSize: 19, color: color.ink });
addText(slide, `Средняя задержка модели в API. A ${decimal(A.mean_latency_ms, 2)} мс, B ${decimal(B.mean_latency_ms, 2)} мс.`, 0.77, 6.43, 11.75, 0.3, { fontSize: 15, color: color.muted });

await pptx.writeFile({ fileName: outPath });

const splitReportRows = Object.entries(splitLabels).map(([key, label]) => {
  const { rows, positive_count, age_mean, age_median } = data.splits[key];
  return [label, number.format(rows), number.format(positive_count), decimal(age_mean, 2), decimal(age_median, 0)];
});
const baselineMetrics = metricLabels.map(([key, label]) => [label, decimal(baseline.metrics[key]), decimal(validation.metrics[key])]);
const academicDriftRows = [[noDriftRun, noDrift], [driftRun, drift]].map(([key, result]) => [
  `\`${key}\``, number.format(result.reference_n), number.format(result.current_n),
  decimal(result.current_age_mean, 2), decimal(result.ks_statistic, 6), pValue(result.p_value),
  decimal(result.threshold, 2), result.should_retrain ? 'Обучение' : 'Пропуск',
]);
const runs = training.comparison_runs.map(({ run_id, name }) =>
  `- [${name}](http://localhost:5000/#/experiments/${training.experiment_id}/runs/${run_id})`);
const coveredScreens = [
  ['Airflow, сценарий без сдвига', 'airflow_no_drift.png'],
  ['Airflow, сценарий со сдвигом', 'airflow_retraining.png'],
  ['Список запусков AutoML', 'mlflow_experiments.png'],
  ['Метрики и параметры MLflow', 'mlflow_metrics.png'],
  ['Кандидат в Staging', 'mlflow_registry_staging.png'],
  ['Реестр после решения', 'mlflow_registry.png'],
  ['Настройки и прогноз Flask', 'flask_traffic_predictions.png'],
  ['Проверка Flask при 70/30', 'flask_traffic_70_30.png'],
  ['Сравнение A/B', 'ab_comparison.png'],
].filter(([, file]) => fs.existsSync(path.join(root, 'evidence', file)));
const evidence = coveredScreens.map(([label, file]) => `- [${label}](evidence/${file})`).join('\n');
const significanceRows = significance.table.map(([correct, incorrect], i) => [['A', 'B'][i], correct, incorrect]);
const noDriftSnapshotPath = ['runs', noDriftRun, 'registry_after_run.json'];
const noDriftSnapshot = fs.existsSync(path.join(reports, ...noDriftSnapshotPath))
  ? ` После первого запуска в снимке реестра ${number.format(json(...noDriftSnapshotPath).model_versions.length)} версия. [Снимок реестра](reports/${noDriftSnapshotPath.join('/')})`
  : '';

const report = `# Отчёт ДЗ5. ML-процесс от мониторинга до A/B-теста

## Данные и ход работы

Базовый классификатор оценивает вероятность годового дохода выше $50 000. Класс 1 соответствует доходу выше этого порога, класс 0 — доходу до порога включительно. Данные Adult v2 (${number.format(data.source_rows)} записей) загружены из OpenML. Числовые признаки подготовлены в формате float64, категориальные — в формате object, метка — int64. [Описание Adult в UCI](https://archive.ics.uci.edu/dataset/2/adult)

Разделение выполнено с seed=${data.seed}. Исходные идентификаторы пяти выборок непересекающиеся. Возраст измерен в годах. Положительные метки во всех выборках взяты из исходных данных.

${mdTable(['Назначение', 'Записей', 'Класс 1', 'Средний возраст', 'Медиана'], splitReportRows)}

Для сценария со сдвигом заранее отобраны ${number.format(data.drift_sampling.age_gte_50)} записей с возрастом от 50 лет и ${number.format(data.drift_sampling.age_lt_50)} записей младше 50 лет из отдельного резерва. Возраст, целевая метка и остальные поля взяты из исходных строк. [Манифест выборок](reports/data_manifest.json)

Airflow запускает проверку ежедневно и по ручному запросу. При превышении порога запускается AutoML, затем внешняя валидация и регистрация. Прошедший валидацию кандидат участвует в A/B через Flask. Состояние обработанной версии данных хранится в MLflow по отпечатку данных.

## Два запуска Airflow

Эталон — выборка начального обучения со средним возрастом ${decimal(drift.reference_age_mean, 2)} года. Для ветвления используется размер сдвига по статистике KS. p-значение отражает результат проверки гипотезы о совпадении распределений возраста.

${mdTable(['Запуск', 'Эталон, n', 'Текущая, n', 'Средний возраст', 'Статистика KS', 'p (KS)', 'Порог', 'Ветка'], academicDriftRows)}

Первый запуск завершил проверку без добавления модели. Во втором статистика KS превысила порог, и сработала ветка обучения. [Проверка без сдвига](reports/runs/${noDriftRun}/drift.json), [проверка со сдвигом](reports/runs/${driftRun}/drift.json)${noDriftSnapshot ? `\n\n${noDriftSnapshot.trim()}` : ''}

${drift.p_value === 0 ? 'Значение p для сдвига меньше диапазона вычислений с плавающей точкой и округлилось до нуля.\n' : ''}

## AutoML и внешняя валидация

PyCaret сравнил ${board.length} алгоритма методом стратифицированной кросс-валидации на ${training.folds} фолдах. Победитель по F1 — **${winner}**. После выбора полный конвейер переобучен на всех ${number.format(training.training_rows)} текущих строках и сохранён как best_model.

${mdTable(boardsHeaders, boardRows)}

MLflow получил ${runs.length} завершённых запуска сравнения с параметрами и метриками через log_experiment=True. [Таблица PyCaret](reports/runs/${driftRun}/leaderboard.csv), [метаданные обучения](reports/runs/${driftRun}/training.json)

${runs.join('\n')}

Обе модели проверены на одной внешней выборке из ${number.format(validation.metrics.n)} записей. F1 кандидата ${decimal(validation.metrics.f1)} ${validation.passed ? 'достиг' : 'оказался ниже'} порога ${decimal(validation.f1_minimum, 2)}. [Валидация A](reports/baseline.json), [валидация B](reports/runs/${driftRun}/validation.json)

${mdTable(['Метрика', 'A, логистическая регрессия', `B, ${winner}`], baselineMetrics)}

## MLflow Model Registry

${mdTable(['Участник', 'Во время A/B', 'После решения', 'ID запуска'], modelRows.map((row, i) => [...row, `\`${i === 0 ? baseline.run_id : registry.training_run_id}\``]))}

Каждая версия хранит полный конвейер и связана с запуском, параметры и метрики которого видны в MLflow. [Реестр](http://localhost:5000/#/models/adult_income_classifier), [запись регистрации B](reports/runs/${driftRun}/registry.json)

## Итоговый A/B-тест

Эксперимент ${ab.experiment_id} — офлайн-воспроизведение ${number.format(A.n + B.n)} отложенных записей по HTTP. Версии и доли 50/50 зафиксированы до отправки. Отдельная проверка выполнила реальные запросы при двух настройках. В колонке p приведён результат двусторонней биномиальной проверки доли A. [Маршрутизация итогового опыта](http://localhost:8000/?experiment_id=${ab.experiment_id})

${mdTable(['Настройка A/B', 'Запросов A', 'Запросов B', 'p (биномиальный)'], trafficRows)}

${mdTable(['Показатель', `A, версия ${A.model_version}`, `B, версия ${B.model_version}`], [
  ...metricRows,
  ['Средняя задержка модели, мс', decimal(A.mean_latency_ms, 2), decimal(B.mean_latency_ms, 2)],
])}

Строки матрицы ошибок соответствуют фактическим классам 0 и 1, столбцы — предсказанным классам 0 и 1.

${mdTable(['Группа', 'TN', 'FP', 'FN', 'TP'], [['A', ...A.confusion_matrix.flat()], ['B', ...B.confusion_matrix.flat()]])}

Accuracy B − A составила ${pp(accuracyDelta, true)} 95%-й доверительный интервал по методу Ньюкомба на основе интервалов Уилсона — от ${pp(interval.low)} до ${pp(interval.high)} Разница Recall составила ${pp(B.recall - A.recall, true)}, разница F1 — ${pp(B.f1 - A.f1, true)} [JSON с метриками](reports/ab_results.json), [таблица и график](reports/ab_comparison.html), [проверка долей](reports/traffic_smoke.json)

Разница средней задержки вычисления B − A составила ${decimal(B.mean_latency_ms - A.mean_latency_ms, 2)} мс. Задержка измерялась дополнительно к заранее заданным критериям качества.

Нулевая гипотеза предполагает одинаковую вероятность правильного ответа в группах. ${testSummary}${significance.test === 'chi-square' ? `, χ² = ${decimal(significance.statistic, 4)}` : ''}. При уровне значимости ${decimal(significance.alpha, 2)} ${significance.p_value < significance.alpha ? 'нулевая гипотеза отвергается' : 'оснований отвергнуть нулевую гипотезу нет'}.

Минимальная ожидаемая частота в таблице ${decimal(Math.min(...significance.expected_counts.flat()), 2)}. ${significance.test === 'chi-square' ? 'Все ожидаемые частоты превышают 5, поэтому применён критерий χ².' : 'Есть малая ожидаемая частота, поэтому применён точный тест Фишера.'}

${mdTable(['Группа', 'Верных прогнозов', 'Ошибок'], significanceRows)}

## Итоговое решение

Перевод допускается, если одновременно пройдена внешняя валидация, Accuracy B выше Accuracy A, p строго меньше ${decimal(significance.alpha, 2)}, потери F1 и Recall укладываются в допуски ${pp(f1Drop)} и ${pp(recallDrop)} соответственно.

**${finalTitle}.** ${conclusion}

Стадия кандидата после решения указана в таблице реестра. [Протокол решения](reports/promotion_decision.json)

## Ограничения

Это локальный учебный эксперимент. Выборки построены из одного исторического набора данных, а сдвиг сформирован отбором по возрасту. Итог относится к указанным версиям моделей и отложенным строкам Adult Income. Задержка измерена внутри Flask для вызовов предсказания класса и вероятности. Конверсия, выручка и вовлечённость требуют данных о поведении пользователей. В Adult Income таких данных нет.

${evidence ? `## Снимки выполнения\n\n${evidence}\n` : ''}`;
fs.writeFileSync(path.join(root, 'REPORT_RU.md'), report, 'utf8');
