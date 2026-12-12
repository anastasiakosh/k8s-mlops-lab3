from functools import partial
from kfp import compiler, dsl
from kfp.dsl import Dataset, HTML, Input, Metrics, Model, Output

FEATURES = [
    'cpu_load',
    'mem_usage',
    'net_rx_kb',
    'net_tx_kb',
    'ssh_failed_attempts',
    'open_fds',
]

ml_step = partial(
    dsl.component,
    base_image='python:3.11-slim',
    packages_to_install=['scikit-learn', 'pandas', 'joblib'],
)


@ml_step()
def collect_telemetry(
    dataset_out: Output[Dataset],
    features: list[str],
    n_samples: int = 1000,
):
    import pandas as pd
    from sklearn.datasets import make_classification

    X, y = make_classification(
        n_samples=n_samples,
        n_features=len(features),
        n_informative=4,
        n_redundant=1,
        weights=[0.85, 0.15],
        random_state=42,
    )
    df = pd.DataFrame(X, columns=features)
    df['is_anomaly'] = y
    df.to_csv(dataset_out.path, index=False)
    print(f'Зібрано {len(df)} записів телеметрії. Аномалій: {y.sum()}')


@ml_step()
def train_and_evaluate(
    dataset_in: Input[Dataset],
    model_out: Output[Model],
    metrics_out: Output[Metrics],
    report_html: Output[HTML],
    n_estimators: int = 50,
) -> float:
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
    from sklearn.model_selection import train_test_split

    df = pd.read_csv(dataset_in.path)
    X = df.drop(columns=['is_anomaly'])
    y = df['is_anomaly']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators, class_weight='balanced', random_state=42
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    f1 = float(f1_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred))
    rec = float(recall_score(y_test, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    metrics_out.log_metric('f1_score', round(f1, 4))
    metrics_out.log_metric('precision', round(prec, 4))
    metrics_out.log_metric('recall', round(rec, 4))

    html_content = f"""
    <html>
    <body style="font-family: sans-serif; padding: 16px;">
        <h3>Звіт валідації моделі виявлення аномалій</h3>
        <p><b>F1-Score:</b> {f1:.4f} | <b>Precision:</b> {prec:.4f} | <b>Recall:</b> {rec:.4f}</p>
        <table border="1" cellpadding="8" style="border-collapse: collapse; text-align: center;">
            <tr style="background-color: #f2f2f2;">
                <th></th><th>Прогноз: Норма (0)</th><th>Прогноз: Аномалія (1)</th>
            </tr>
            <tr><td><b>Факт: Норма (0)</b></td><td style="background:#e6ffed;">TN = {tn}</td><td style="background:#ffeef0;">FP = {fp}</td></tr>
            <tr><td><b>Факт: Аномалія (1)</b></td><td style="background:#ffeef0;">FN = {fn}</td><td style="background:#e6ffed;">TP = {tp}</td></tr>
        </table>
    </body>
    </html>
    """
    with open(report_html.path, 'w') as f:
        f.write(html_content)

    joblib.dump(clf, model_out.path)
    print(f'Навчання завершено. F1-score = {f1:.4f}')
    return f1


@ml_step()
def run_inference(model_in: Input[Model], features: list[str]):
    import joblib
    import pandas as pd

    clf = joblib.load(model_in.path)
    live_nodes = pd.DataFrame(
        [
            [0.15, 0.40, 120.0, 95.0, 0.0, 110.0],
            [2.45, 1.90, 980.0, 1450.0, 3.2, 890.0],
        ],
        columns=features,
    )

    preds = clf.predict(live_nodes)
    probs = clf.predict_proba(live_nodes)[:, 1]

    for idx, (pred, prob) in enumerate(zip(preds, probs), start=1):
        status = 'ANOMALY DETECTED' if pred == 1 else 'NORMAL'
        print(f'Node-{idx}: {status} (ймовірність: {prob:.2%})')


@dsl.pipeline(
    name='unix-anomaly-detection-pipeline',
    description='MLOps пайплайн моніторингу аномалій Unix-хостів із Quality Gate',
)
def anomaly_pipeline(
    n_samples: int = 1000,
    n_estimators: int = 50,
    min_f1_threshold: float = 0.80,
):
    telemetry_task = collect_telemetry(features=FEATURES, n_samples=n_samples)
    train_task = train_and_evaluate(
        dataset_in=telemetry_task.outputs['dataset_out'],
        n_estimators=n_estimators,
    )

    with dsl.If(train_task.outputs['Output'] >= min_f1_threshold, name='quality-gate-passed'):
        run_inference(model_in=train_task.outputs['model_out'], features=FEATURES)


if __name__ == '__main__':
    compiler.Compiler().compile(
        pipeline_func=anomaly_pipeline,
        package_path='unix_anomaly_pipeline.yaml',
    )
    print('Скомпільовано -> unix_anomaly_pipeline.yaml')
