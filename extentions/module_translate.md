## What Prompt Translate is For
([Читать на русском языке](#для-чего-нужен-prompt-translate))

Prompt Translate translates both positive and negative prompts. It offers online translation via Google Translate as well as a local model, MarianMT. Automatic translation can be integrated into the prompt processing workflow, while a **Translate** button allows for manual translation. In offline mode, the tool detects non-English text and translates it into English. In online mode, you can specify the source and target languages.

## Getting Started

1. Go to **Extensions → In Generation → Prompt Translate**.
2. Choose between the online Google Translate service or the local offline model.
3. Enter your positive prompt in the standard prompt field; provide a negative prompt if needed.
4. To enable automatic translation, check the **Enabled** box. For manual translation, use the corresponding **Translate** button.

## Interface Elements and Settings

### `Enabled`

**Default:** Disabled.

When enabled, this feature translates your positive and negative prompts during the generation process—before the text is prepared for the model. The original text in the visible prompt fields remains unchanged. This setting does not affect the manual translation buttons; they remain functional even if **Enabled** is turned off.

The **Use offline model (local MarianMT)** option determines which translation engine is used for automatic translation. If disabled, the tool uses Google Translate based on the **From** and **To** language settings. If enabled, the extension detects the language and translates any non-English segments into English; the **From** and **To** settings do not apply when using this local mode.

### `Translate (online)`

This button appears when the offline mode is disabled. It translates any non-empty positive or negative prompts from the **From** language to the **To** language and displays the results in the preview fields. This button functions independently of the **Enabled** setting. The original text in the main prompt fields will not be replaced. To view the preview fields, enable **See translated prompts after click Generate**; this checkbox reveals the preview area.

The code sends the complete, non-empty text via `GoogleTranslator`. Unlike the local mode, online translation does not break the text down into protected segments. This feature requires access to an external translation service. Do not use this mode for confidential text if you do not wish to transmit it to an external translation provider.

### `Translate (offline)`

This button appears when **Use offline model (local MarianMT)** is enabled. It translates the positive and negative prompt text, displaying the results only in the preview fields. The main prompt fields remain unchanged; the **Enabled** checkbox is not required for manual translation. To view the preview fields, enable **See translated prompts after click Generate**; this checkbox reveals the preview area.

When used for a specific language for the first time, the local translator attempts to download a Helsinki-NLP OPUS-MT model (typically 300–500 MB) into the translator's model directory. Once downloaded, the model can be used without an internet connection. Offline translation automatically detects the language and translates it into English; the language selection controls apply only to online translation.

The local translator attempts to preserve existing English segments and special prompt markers—such as `<lora:...>`, `__wildcards__`, `[[arrays]]`, and weights like `(word:1.2)`—while translating the non-English text. If the model fails to download or an error occurs during translation, the system logs a message and uses the original text for the corresponding prompt.

### `From`

**Default:** `auto`.

Select the source language for **online translation**. Setting this to `auto` allows Google Translate to determine the language automatically. The list is populated with language codes supported by the installed version of `GoogleTranslator`. Manual selection can be useful for short phrases or text containing ambiguous language. This setting does not affect local, offline translation.

### `To`

**Default:** `en`.

Select the target language for **online translation**. By default, text is translated into English. This setting does not affect local, offline translation, which always translates into English.

### `🔃` Button

Swaps the source and target languages ​​for online translation, provided that **From** is explicitly set and differs from **To**. If **From** is set to `auto`, or if the selected source and target languages ​​are the same, the button resets the settings to `From = auto` and `To = en`. This has no effect on offline translation.

### `Use offline model (local MarianMT)`

**Default:** Disabled.

Enable this checkbox to use a local translator instead of Google Translate. The interface updates the button label, changing **Translate (online)** to **Translate (offline)**. When enabled, this selection also determines the translator used for generation. The required model is downloaded upon first use, then stored and run locally.

### `See translated prompts after click Generate`

**Default:** Disabled.

Displays the **Prompt translate** and **Negative Translate** preview fields. Once a standard **Generate** operation is complete, the extension populates these fields with the translation used during the task (if auto-translation was enabled). If auto-translation was disabled, the callback simply displays the original prompt without performing any translation.

This post-generation preview is linked to the standard **Generate** button. Separate trigger buttons **Prompt Batch** and **Image Batch** do not trigger this callback. Manual online and offline translation also write their results to the preview fields; if that section is hidden, enable this checkbox to view the output.

## Automatic Translation During Generation

1. Open the **Prompt Translate** tab.
2. Enable **Enabled**.
3. Select either online or offline translation.
4. For online translation, specify the **From** and **To** languages. For offline translation, no language selection is required.
5. Enter your prompt (and negative prompt, if needed) into the standard input fields.
6. Start the generation process.

Translation occurs when a task undergoes prompt processing. This applies to standard generation as well as text-based tasks from **Prompt Batch**, as every item in the queue passes through the generation worker. **Image Batch** entries also utilize this setting, provided the selected action involves processing a text prompt.

## Manual Translation

### Online: Translate and Replace Main Prompt Fields

1. Ensure **Use offline model (local MarianMT)** is disabled.
2. Select the **From** and **To** languages.
3. Enter your prompt (and negative prompt, if needed).
4. Click **Translate (online)**.
5. Review the translation in the main fields, make any necessary edits, and start the generation.

### Offline: View Translation

1. Enable **Use offline model (local MarianMT)**.
2. Enable **See translated prompts after click Generate** to display the preview fields.
3. Enter your prompt (and negative prompt, if needed).
4. Click **Translate (offline)**.
5. View the English translation in the preview fields. The original prompt fields will remain unchanged.

The offline translation button only displays the result; it does not copy the translated text back into the main prompt fields. To use local translation during generation, enable the **Enabled** option and proceed with the standard generation process.

## Results and Troubleshooting

Prompt Translate does not create files on its own. Generation results are saved using the standard Fooocus Extend mechanism. Manual online translation populates the preview area. Manual offline translation also populates only the preview area.

- **Automatic translation did not work.** Ensure that **Enabled** is selected. Simply choosing languages ​​or enabling an offline model does not automatically activate translation.
- **Offline results are not visible.** Enable **See translated prompts after click Generate** to display the preview area.
- **Local translation failed during the first use.** Upon the first run, the system downloads a language model. Ensure your computer can connect to the model host for this initial download; subsequent uses will rely on a local copy. If a translation error occurs, the original text is returned.
- **Online translation failed.** The function calls `GoogleTranslator` directly and does not catch exceptions. Check your network connection and try again; for short or ambiguous text, manually specify the **From** language.

## Для чего нужен Prompt Translate
([Read in English](#what-prompt-translate-is-for))

Prompt Translate переводит положительный и отрицательный prompt. Доступны онлайн-перевод через Google Translate и локальная модель MarianMT. Автоперевод включается в обработку prompt; кнопка **Translate** позволяют вручную получить перевод. Офлайн-режим переводит распознанный неанглийский текст на английский. В онлайн-режиме можно выбрать исходный и целевой языки.

## Перед началом

1. Откройте **Extention → in generation → Prompt Translate**.
2. Выберите онлайн-перевод Google Translate или локальную офлайн-модель.
3. Введите положительный prompt в обычное поле prompt. Отрицательный prompt заполните при необходимости.
4. Для автоперевода включите **Enabled**. Для ручного перевода используйте соответствующую кнопку Translate.

## Элементы интерфейса и настройки

### `Enabled`

**По умолчанию:** выключено.

Включает перевод положительного и отрицательного prompt во время генерации — до подготовки текста для модели. Исходный текст в видимых полях prompt при этом не заменяется. Флажок не управляет ручными кнопками: ими можно пользоваться, даже если **Enabled** выключен.

Параметр **Use offline model (local MarianMT)** определяет, какой переводчик используется при автопереводе. Если он выключен, применяется Google Translate с настройками **From** и **To**. Если включён, Extend определяет язык и переводит неанглийские фрагменты на английский; **From** и **To** не задают язык для этого локального режима.

### `Translate (online)`

Эта кнопка видна, когда офлайн-режим выключен. Она переводит непустые положительный и отрицательный prompt с языка **From** на язык **To**, записывает перевод в поля предпросмотра. Кнопка работает независимо от **Enabled**. Основной текст заменён не будет. Чтобы увидеть поля предпросмотра, включите **See translated prompts after click Generate**: этим флажком показывается область предпросмотра.

Код отправляет полный непустой текст через `GoogleTranslator`; в отличие от локального режима, онлайн-перевод не разбивает текст на защищённые фрагменты. Для работы требуется доступ к внешнему сервису перевода. Не используйте этот режим для конфиденциального текста, если не хотите передавать его внешнему переводчику.

### `Translate (offline)`

Эта кнопка видна, когда включён **Use offline model (local MarianMT)**. Она переводит положительный и отрицательный текст только в поля предпросмотра. Основные поля prompt не заменяются; флажок **Enabled** для ручного перевода не требуется. Чтобы увидеть поля предпросмотра, включите **See translated prompts after click Generate**: этим флажком показывается область предпросмотра.

При первом использовании для языка локальный переводчик пытается загрузить модель Helsinki-NLP OPUS-MT размером обычно 300–500 МБ в папку моделей переводчика. После загрузки модель можно применять без интернета. Офлайн-перевод определяет язык сам и переводит на английский; переключатели языков относятся к онлайн-переводу.

Локальный переводчик старается сохранить английские фрагменты и специальные маркеры prompt — например, `<lora:...>`, `__wildcards__`, `[[arrays]]` и веса вида `(word:1.2)` — переводя неанглийский текст. Если модель не удаётся скачать или перевод завершается ошибкой, обработчик записывает сообщение в лог и использует исходный текст для соответствующего prompt.

### `From`

**По умолчанию:** `auto`.

Выберите исходный язык для **онлайн-перевода**. Значение `auto` поручает его определение Google Translate. Список заполняется кодами языков, доступными установленной версии `GoogleTranslator`. Ручной выбор может помочь для коротких фраз или текста с неоднозначным языком. На локальный офлайн-перевод эта настройка не влияет.

### `To`

**По умолчанию:** `en`.

Выберите целевой язык для **онлайн-перевода**. По умолчанию выполняется перевод на английский. На локальный офлайн-перевод эта настройка не влияет: он переводит на английский.

### Кнопка `🔃`

Меняет местами исходный и целевой языки онлайн-перевода, если **From** задан явно и отличается от **To**. Если **From** равен `auto` или выбранные языки совпадают, кнопка возвращает `From = auto` и `To = en`. На офлайн-перевод не влияет.

### `Use offline model (local MarianMT)`

**По умолчанию:** выключено.

Включите этот флажок, чтобы использовать локальный переводчик вместо Google Translate. Интерфейс заменяет видимую кнопку: **Translate (online)** переключается на **Translate (offline)**. При включённом **Enabled** этот же выбор задаёт переводчик для генерации. При первом использовании нужная модель скачивается; затем хранится и запускается локально.

### `See translated prompts after click Generate`

**По умолчанию:** выключено.

Показывает поля предпросмотра **Prompt translate** и **Negative Translate**. После завершения стандартного **Generate** Extend помещает туда перевод, записанный в задании при включённом автопереводе. Если автоперевод был выключен, callback выводит исходный prompt; самостоятельно он его не переводит.

Послепусковой предпросмотр привязан к обычной кнопке **Generate**. Отдельные кнопки запуска **Prompt Batch** и **Image Batch** этот callback не вызывают. Ручной онлайн- и офлайн-перевод тоже записывают результат в поля предпросмотра; если область скрыта, включите этот флажок, чтобы увидеть результат.

## Автоматический перевод при генерации

1. Откройте вкладку **Prompt Translate**.
2. Включите **Enabled**.
3. Выберите онлайн- или офлайн-перевод.
4. Для онлайн-перевода задайте **From** и **To**. Для офлайн-перевода выбирать язык не нужно.
5. Введите prompt и, если требуется, negative prompt в обычные поля.
6. Запустите генерацию.

Перевод выполняется, когда задание проходит обработку prompt. Это относится к обычной генерации и текстовым заданиям из **Prompt Batch**: каждый элемент очереди проходит через worker генерации. Записи **Image Batch** также используют эту настройку, если выбранное действие обрабатывает текстовый prompt. 

## Ручной перевод

### Онлайн: перевести и заменить основные поля prompt

1. Оставьте **Use offline model (local MarianMT)** выключенным.
2. Выберите **From** и **To**.
3. Введите положительный и, если нужно, отрицательный prompt.
4. Нажмите **Translate (online)**.
5. Проверьте перевод в основных полях, при необходимости отредактируйте его и запускайте генерацию.

### Офлайн: посмотреть перевод

1. Включите **Use offline model (local MarianMT)**.
2. Включите **See translated prompts after click Generate**, чтобы показать поля предпросмотра.
3. Введите положительный и, если нужно, отрицательный prompt.
4. Нажмите **Translate (offline)**.
5. Прочитайте английский перевод в полях предпросмотра. Исходные поля prompt останутся без изменений.

Офлайн-кнопка только показывает перевод. Она не переносит его обратно в основные поля prompt. Чтобы при генерации использовать локальный перевод, включите **Enabled** и запустите обычный процесс генерации. 

## Результаты и устранение проблем

Prompt Translate сам по себе не создаёт файлов. Результаты генерации сохраняются обычным механизмом Fooocus Extend. Ручной онлайн-перевод заполняет предпросмотр. Ручной офлайн-перевод заполняет только предпросмотр.

- **Автоперевод не сработал.** Проверьте, включён ли **Enabled**. Выбор языков или включение офлайн-модели сами по себе не активируют автоматический перевод.
- **Офлайн-результат не виден.** Включите **See translated prompts after click Generate**, чтобы показать область предпросмотра.
- **При первом использовании локальный переводчик ничего не перевёл.** При первом запуске он загружает языковую модель. Проверьте, что компьютер может подключиться к хосту модели для первой загрузки; затем используется локальная копия. Если перевод завершился ошибкой, код возвращает исходный текст.
- **Онлайн-перевод завершается ошибкой.** Функция вызывает `GoogleTranslator` напрямую и не перехватывает исключения. Проверьте подключение к сети и попробуйте снова; для короткого неоднозначного текста укажите язык **From** вручную.

