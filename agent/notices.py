"""无需调用模型即可发出的运行提示。"""

_NOTICES = {
    "zh": {
        "review": "执行前请确认模型参数，可直接修改。",
        "parameters": "请补充以下参数。",
        "no_more": "没有可补充的新信息，已暂停处理。",
        "repeated": "下一步与已执行的计划重复，已暂停并保留现有结果。",
        "incomplete": "本批操作已执行，未能确认整个任务是否完成。",
        "failed": "{tool} 执行失败，已停止后续操作。",
        "saved": "已保存的成果见附件。",
    },
    "zh-hant": {
        "review": "執行前請確認模型參數，可直接修改。",
        "parameters": "請補充以下參數。",
        "no_more": "沒有可補充的新資訊，已暫停處理。",
        "repeated": "下一步與已執行的計畫重複，已暫停並保留現有結果。",
        "incomplete": "本批操作已執行，未能確認整個任務是否完成。",
        "failed": "{tool} 執行失敗，已停止後續操作。",
        "saved": "已儲存的結果請見附件。",
    },
    "en": {
        "review": "Review or adjust the model parameters before running.",
        "parameters": "Please provide the following parameters.",
        "no_more": "No new information was available. Processing has paused.",
        "repeated": "The next steps repeat completed work. Processing has paused and existing results are preserved.",
        "incomplete": "This batch ran, but I could not confirm whether the full task is complete.",
        "failed": "{tool} failed. The remaining steps were stopped.",
        "saved": "Saved results are attached.",
    },
    "ja": {
        "review": "実行前にモデルのパラメータを確認・変更できます。",
        "parameters": "次のパラメータを指定してください。",
        "no_more": "新しい情報がないため、処理を一時停止しました。",
        "repeated": "次の手順が実行済みの処理と重複するため、結果を保持して一時停止しました。",
        "incomplete": "今回の処理は実行されましたが、タスク全体の完了は確認できませんでした。",
        "failed": "{tool} が失敗したため、後続の処理を停止しました。",
        "saved": "保存済みの結果を添付しました。",
    },
    "ko": {
        "review": "실행 전 모델 매개변수를 확인하거나 변경하세요.",
        "parameters": "다음 매개변수를 지정해 주세요.",
        "no_more": "추가 정보가 없어 처리를 일시 중지했습니다.",
        "repeated": "다음 단계가 이미 실행한 작업과 중복되어 결과를 유지하고 일시 중지했습니다.",
        "incomplete": "이번 단계는 실행했으나 전체 작업의 완료 여부는 확인하지 못했습니다.",
        "failed": "{tool} 실행에 실패하여 후속 작업을 중단했습니다.",
        "saved": "저장된 결과를 첨부했습니다.",
    },
    "fr": {
        "review": "Vérifiez ou ajustez les paramètres du modèle avant l’exécution.",
        "parameters": "Veuillez préciser les paramètres suivants.",
        "no_more": "Traitement suspendu faute de nouvelles informations.",
        "repeated": "Les étapes prévues ont déjà été exécutées. Traitement suspendu et résultats conservés.",
        "incomplete": "Ce lot a été exécuté. Impossible de confirmer si la tâche est terminée.",
        "failed": "Échec de {tool}. Les étapes suivantes ont été interrompues.",
        "saved": "Les résultats enregistrés sont joints.",
    },
    "de": {
        "review": "Modellparameter vor der Ausführung prüfen oder ändern.",
        "parameters": "Bitte geben Sie die folgenden Parameter an.",
        "no_more": "Keine neuen Informationen verfügbar. Die Verarbeitung wurde angehalten.",
        "repeated": "Die nächsten Schritte wurden bereits ausgeführt. Die Verarbeitung wurde angehalten. Vorhandene Ergebnisse bleiben erhalten.",
        "incomplete": "Dieser Durchlauf wurde ausgeführt. Ob die gesamte Aufgabe abgeschlossen ist, bleibt unklar.",
        "failed": "{tool} ist fehlgeschlagen. Die weiteren Schritte wurden gestoppt.",
        "saved": "Die gespeicherten Ergebnisse finden Sie im Anhang.",
    },
    "es": {
        "review": "Revisa o ajusta los parámetros del modelo antes de ejecutar.",
        "parameters": "Indique los siguientes parámetros.",
        "no_more": "El proceso se ha pausado por falta de información nueva.",
        "repeated": "Los pasos siguientes ya se ejecutaron. El proceso se ha pausado y se conservan los resultados.",
        "incomplete": "Se ejecutó este lote, pero no se pudo confirmar si la tarea ha finalizado.",
        "failed": "Falló {tool}. Se detuvieron los pasos siguientes.",
        "saved": "Se adjuntan los resultados guardados.",
    },
}


def notice(language, key):
    tag = (language or "en").lower().replace("_", "-")
    if tag.startswith(("zh-tw", "zh-hk", "zh-mo", "zh-hant")):
        tag = "zh-hant"
    return _NOTICES.get(tag, _NOTICES.get(tag.split("-")[0], _NOTICES["en"]))[key]
