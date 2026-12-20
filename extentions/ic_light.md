## What IC-Light Does
([Читать на русском языке](#что-делает-IC-Light))

IC-Light alters the lighting of an image using a model based on Stable Diffusion 1.5. Before processing, the extension automatically isolates the subject—the **Foreground**—from the uploaded image. The model then uses a text prompt describing the desired lighting, a selected lighting mode, and—in the case of the `fbc` model—an optional background image.

The extension offers three models: `fc`, `fbc`, and `fcon`. These are not different quality settings, but rather distinct model variants that use different conditioning methods. The output is a newly generated image; it is not merely a lighting filter applied to the original, meaning the original pixels may be altered.

## Quick Start

1. Open the **IC-Light** extension.
2. Upload your source image to the **Foreground** section. This image should contain the subject or person whose lighting you wish to change.
3. Select an **IC-Light model**.
4. Enter a description of the desired lighting in the **Lighting prompt** field, or choose an option from the **Lighting Quick List**.
5. Select a mode from the lighting list provided for your chosen model.
6. If using the `fbc` model with the "Use Background Image" or "Use Flipped Background Image" option enabled, upload an image to the **Background (fbc)** section.
7. Adjust the **Advanced options** if necessary, then click **Relight**.

For your first test, leave the advanced settings at their defaults and generate a single result. Once complete, it will appear in the gallery. If you generate multiple results, they will appear as they are finished.

## Input Images and Processing Methods

### Foreground

The **Foreground** is the only mandatory input. Upload the source photograph or image containing the subject you wish to re-light.

Please note that the automatic background removal process may struggle with complex edges, transparent objects, hair, or subjects that are similar in color to their surroundings. If the object boundary is not defined correctly, the model may produce unwanted halos or retain parts of the original environment.

When loading a **Foreground** image, the **Image Width** and **Image Height** values ​​are automatically adjusted based on the image dimensions: the longer side is typically scaled to approximately 768 pixels or less, with dimensions rounded to a multiple of 64 and constrained within an allowable range. These values ​​can be adjusted manually after loading.

### Background (fbc)

**Background (fbc)** is an additional image used exclusively by the `fbc` model, and only when `Use Background Image` or `Use Flipped Background Image` is selected under **Lighting Preference — fbc**.

Selecting `Use Flipped Background Image` horizontally mirrors the loaded background. The background is resized to the processing dimensions via center-cropping, which may result in the edges being trimmed.

The `Ambient`, `Left Light`, `Right Light`, `Top Light`, and `Bottom Light` modes do not apply the corresponding lighting to the loaded background. Instead, they replace it with a generated gray background or gradient, which is then provided to the model as a condition. For example, `Top Light` creates a gradient that is lighter at the top and darker at the bottom; consequently, the final output may feature a gray gradient background.

If a background loading mode is selected but the **Background (fbc)** field is empty, the system will display a warning and default to `Ambient`.

## Models and Lighting Modes

### `fc — Text + Light Direction`

Suitable for cases where the light direction needs to be specified via text and a simple directional selection, without requiring a separate background image.

The following options are available for `fc`:

- `None (prompt only)` — no directional gradient is created; the result is generated based on the text prompt and the **Foreground** condition.

- `Left Light` — a light gradient transitioning from left to right. - `Right Light` — a gradient in the opposite direction.

- `Top Light` — lighter at the top, darker at the bottom.

- `Bottom Light` — lighter at the bottom, darker at the top.

For directional modes, a synthetic gradient is generated, which contributes to the formation of the initial image. The **Lowres Denoise (for initial latent)** setting affects this initial pass in `fc` and `fcon` modes; when set to `None (prompt only)`, the initial pass is performed without a background gradient, meaning this parameter is effectively unused at that stage.

### `fbc — Foreground + Background`

Use `fbc` when you want to provide the model with both a foreground and a background condition. In this mode, the foreground is always encoded together with one of the background options: a loaded background image, a gray background, or a directional gradient.

The following options are available for `fbc`:

- `Use Background Image` — use the loaded background image as is.

- `Use Flipped Background Image` — use the loaded background image, flipped horizontally.

- `Ambient` — create a uniform gray background instead of using a loaded image.

- `Left Light`, `Right Light`, `Top Light`, `Bottom Light` — create a gray directional gradient corresponding to the chosen direction.

Unlike `fc` or `fcon`, in `fbc` mode, the loaded or synthetic background is used as a condition for the model, rather than as the initial latent for the first pass. The **Lowres Denoise (for initial latent)** setting is hidden when using `fbc` and is not passed to its generator.

### `fcon — fc variant (alt weights)`

`fcon` operates according to the same scheme as `fc`, but uses a different set of weights. There is no separate background image for it. The same directional options are available: `None (prompt only)`, `Left Light`, `Right Light`, `Top Light`, and `Bottom Light`. These are alternative weights that you can try if the `fc` effect seems too weak; however, this does not guarantee a stronger or better result.

## Lighting Prompt and Example Lists

The **Lighting Prompt** serves as the primary positive text prompt for the model. Describe the desired atmosphere and lighting characteristics—for example, `soft warm window light` or `cool cinematic top lighting`. Try to describe the specific lighting you want to achieve, rather than simply repeating the direction selected from the radio button list.

The **Lighting Quick List** provides ready-made examples. The set of examples changes depending on the selected model: for `fbc`, the prompts include descriptions of both the character and the lighting, while for `fc` and `fcon`, the prompts focus on general lighting conditions. When an example is selected, it is added to the prompt processor alongside any text you have already entered.

The **Added Prompt** is appended to the main prompt during generation. The default value is `best quality`. You can leave this as is unless you wish to specify additional style or quality parameters.

The **Negative Prompt** defines elements that the model should avoid. The default value is: `lowres, bad anatomy, bad hands, cropped, worst quality`.

## Advanced Options

These settings are located within the collapsible **Advanced Options** section.

### Image Width and Image Height

The default values ​​are 512 × 512. These define the working width and height. Each dimension can be set between 256 and 1024 pixels, in increments of 64. When a foreground image is loaded, these fields adjust automatically, though they can also be configured manually.

The dimensions affect the level of detail, aspect ratio, processing time, and VRAM usage. Increasing the size may lead to an "out of VRAM" error. The source image is adjusted to these dimensions via center-cropping; consequently, if the aspect ratios do not match, the edges of the original image may be lost.

### Random and Seed

By default, **Random** is disabled, and the **Seed** is set to `12345`. When Random is disabled, the specified seed is used; reusing the same settings and seed allows for more reproducible results.

If **Random** is enabled, the Seed field is hidden, and a new random starting value is selected before execution begins. When generating multiple variations, the base seed is incremented by one for each subsequent result. Thus, a series will use a sequence of seeds rather than the same seed for every image.

### Image Number

The range is 1 to 8, with a default of 1. This represents the number of consecutive generations performed for a single input image. If the value is greater than 1, the results appear in an intermediate gallery as they are completed. Both processing time and the total number of output images increase with the number of variations.

### Steps

The number of diffusion steps, ranging from 1 to 100. The default is 25 for `fc`/`fcon` and 20 for `fbc`; the interface automatically adjusts this value when you switch models. Generally, more steps require more computation and time, but they do not guarantee a proportionally better image.

### CFG Scale

The strength with which the model adheres to the text prompt, ranging from 1 to 32. The default is 2.0 for `fc`/`fcon` and 7.0 for `fbc`. The value for `fbc` is higher because it utilizes a different model architecture; therefore, CFG values ​​should not be considered directly comparable across different models.

### Lowres Denoise (for initial latent)

The range is 0.1–1.0, with a default of 0.9. This is used only by the `fc` and `fcon` models when a directional gradient is selected and serves as the source image for the first pass. This setting adjusts the intensity of the redrawing process for this initial image: a higher value results in more significant changes, though this does not necessarily yield a better outcome. For the `None (prompt only)` option and the `fbc` model, this parameter has no effect on generation.

### Highres Scale

Range: 1.0–3.0; default: 1.5. This defines the scale of the second, refinement pass relative to the Image Width and Image Height. The final dimensions are rounded to the nearest multiple of 64. Increasing the scale boosts the final resolution but also raises memory and processing time requirements.

### Highres Denoise

Range: 0.1–0.9; default: 0.5. This controls the degree of change applied to the image during the second, high-resolution pass. A higher value grants the model more freedom to redraw details; however, an excessively high value may cause the result to deviate significantly from the image produced in the first pass. This stage is performed by all three models.

## Preview and Results

During generation, the top window displays the processing progress along with a rough preview. This preview is rendered using Fooocus’s lightweight preview decoder.

Every result is also saved to the main Fooocus image log. Files are typically stored in the `outputs/<date>/` directory and are assigned a filename prefixed with `iclight_fc`, `iclight_fbc`, or `iclight_fcon`, followed by a timestamp and a random component; the file extension is determined by the Fooocus output format setting.

The generation parameters—including the model, background source, seed, result index within the sequence, Steps, CFG Scale, Highres Scale, Highres Denoise, and final resolution—are recorded alongside the image.

...setting; for non-`fbc` modes, "Lowres Denoise" is also specified. For `fbc`, a note is recorded indicating whether a background has been uploaded or a synthetic background is being used. The entry also includes the prompt and negative prompt.

## Practical Examples

### Portrait with soft top lighting (no custom background)

Select `fc` or `fcon`, set the lighting to `Top Light`, enter a prompt such as "soft warm portrait lighting," keep "Image Number" at 1, and start with the default values. If you would like a different lighting pattern, try other directional settings.

### Placing a subject onto a custom background

Select `fbc`, upload your subject to **Foreground** and your desired environment to **Background (fbc)**, then set **Lighting Preference — fbc** to `Use Background Image`. In the prompt, describe the desired lighting style and how the subject should integrate with the environment.

### Achieving top lighting with a gradient effect

Select `fbc` and `Top Light`. The system will generate a vertical gray gradient instead of using the uploaded background. For a different gradient pattern, try `Left Light`, `Right Light`, or `Bottom Light`.

### Comparing multiple variations

Keep "Random" disabled, set an appropriate seed, and set **Image Number** to 3. This will generate three variations, with the seed incrementing by one for each. Make a note of the model used and the parameters applied so you can recreate the result if needed.

## Troubleshooting

- **A gray gradient appears instead of the uploaded background.** You likely have a setting like `Top Light` or `Ambient` selected in `fbc`. Change the setting to `Use Background Image` and ensure that an image has been uploaded to the "Background" field.

- **A warning appears stating that the background is missing.** This happens if `Use Background Image` or `Use Flipped Background Image` is selected, but the "Background" field is empty. Upload an image or choose a different mode; if no file is provided, the system defaults to `Ambient`. - **The edges of the object or background are cropped.** The source image is adjusted to the working dimensions via center-cropping. Try setting the "Image Width" and "Image Height" to values ​​that more closely match the aspect ratio of your source image.

- **The object appears with a halo or retains parts of the original background.** The automatic background removal process may have failed to isolate the object accurately. Try using a source image with higher contrast and clearly defined object boundaries.

- **An "Out of VRAM" error occurs.** Reduce the "Image Width/Height" or "Highres Scale" settings. You can also decrease the "Image Number" and run the generation process in smaller batches.

- **Generation takes a long time to load upon the first launch.** During this stage, model weights and core components may be downloading. Please wait for the download to complete; if there is no progress, check your internet connection.

## Что делает IC-Light
([Read in English](#what-ic-light-does))

IC-Light меняет характер освещения изображения с помощью модели на основе Stable Diffusion 1.5. Перед обработкой расширение автоматически выделяет объект на загруженном изображении — **Foreground**. Затем модель использует текстовое описание освещения, выбранный режим света и, для `fbc`, при необходимости отдельное изображение фона.

Расширение предлагает три модели: `fc`, `fbc` и `fcon`. Это не три разных переключателя качества, а три варианта модели и способа задания условий. Результат — новая сгенерированная картинка: это не простое наложение светового фильтра на исходник, и исходные пиксели могут измениться.

## Быстрый запуск

1. Откройте расширение **IC-Light**.
2. Загрузите исходное изображение в **Foreground**. Оно должно содержать объект или человека, освещение которого требуется изменить.
3. Выберите **IC-Light model**.
4. Напишите в **Lighting prompt**, какой вид света нужен, или выберите подходящий пункт в **Lighting Quick List**.
5. Выберите режим в списке света, который отображается для текущей модели.
6. Для `fbc`, если выбран `Use Background Image` или `Use Flipped Background Image`, дополнительно загрузите изображение в **Background (fbc)**.
7. При необходимости настройте параметры в **Advanced options**, затем нажмите **Relight**.

Для первой проверки оставьте расширенные настройки по умолчанию и сделайте один результат. После окончания он появится в галерее. При нескольких результатах они будут добавляться по мере готовности.

## Входные изображения и способы обработки

### Foreground

**Foreground** — единственное обязательное изображение. Загрузите сюда исходную фотографию или изображение, объект на котором нужно переосветить. 

Автоматическое удаление фона может ошибаться на сложных контурах, прозрачных предметах, волосах или объектах, похожих по цвету на окружение. Если граница объекта выделена неверно, модель может получить нежелательные ореолы или сохранить части исходного окружения.

При загрузке Foreground значения **Image Width** и **Image Height** автоматически подстраиваются по размеру изображения: длинная сторона обычно приводится примерно к 768 пикселям или меньше, размеры округляются к шагу 64 и ограничиваются доступным диапазоном. После загрузки их можно изменить вручную.

### Background (fbc)

**Background (fbc)** — дополнительная картинка, используемая только моделью `fbc`, и только если в `Lighting Preference — fbc` выбрано `Use Background Image` или `Use Flipped Background Image`.

Выбор `Use Flipped Background Image` зеркально отражает загруженный фон по горизонтали. Фон приводится к размеру обработки центральным кадрированием, поэтому его края могут обрезаться.

Режимы `Ambient`, `Left Light`, `Right Light`, `Top Light` и `Bottom Light` не накладывают соответствующий свет на загруженный фон. Они заменяют его сгенерированным серым фоном или градиентом и подают этот фон модели как условие. Например, `Top Light` означает светлый градиент сверху и более тёмный снизу; поэтому в результате может остаться серый градиентный фон.

Если выбран режим загрузки фона, но **Background (fbc)** пуст, код показывает предупреждение и переключается на `Ambient`.

## Модели и режимы освещения

### `fc — Text + Light Direction`

Подходит, когда направление света нужно задать текстом и простым выбором направления, без отдельного фонового изображения.

Для `fc` доступны:

- `None (prompt only)` — не создавать направление-градиент; результат формируется по текстовому промпту и условию Foreground.

- `Left Light` — градиент света слева направо.

- `Right Light` — градиент в противоположном направлении.

- `Top Light` — светлее сверху, темнее снизу.

- `Bottom Light` — светлее снизу, темнее сверху.

Для направленных режимов создаётся синтетический градиент, участвующий в формировании начального изображения. **Lowres Denoise (for initial latent)** влияет на этот начальный проход в `fc` и `fcon`; при `None (prompt only)` начальный проход выполняется без фонового градиента, поэтому этот параметр фактически не используется на этом этапе.

### `fbc — Foreground + Background`

Используйте `fbc`, когда хотите задать модели foreground и фоновое условие. Здесь всегда кодируются вместе Foreground и один из вариантов Background: загруженный фон, серый фон или направленный градиент.

Для `fbc` доступны:

- `Use Background Image` — использовать загруженный Background как есть.

- `Use Flipped Background Image` — использовать загруженный Background, отражённый по горизонтали.

- `Ambient` — вместо загрузки создать равномерный серый фон.

- `Left Light`, `Right Light`, `Top Light`, `Bottom Light` — создать серый направленный градиент для соответствующего направления.

В отличие от `fc`/`fcon`, в `fbc` загруженный или синтетический фон используется как условие модели, а не как исходный латент первого прохода. **Lowres Denoise (for initial latent)** для `fbc` скрыт и не передаётся в его генератор.

### `fcon — fc variant (alt weights)`

`fcon` работает по той же схеме, что и `fc`, но использует другой набор весов. Отдельного фонового изображения для него нет. Доступны те же варианты направления: `None (prompt only)`, `Left Light`, `Right Light`, `Top Light`, `Bottom Light`. Это альтернативные веса и их можно попробовать, если эффект `fc` кажется слишком слабым; это не гарантия более сильного или лучшего результата.

## Lighting prompt и списки примеров

**Lighting prompt** — основной положительный текстовый запрос к модели. Пишите желаемую атмосферу и характер освещения, например `soft warm window light` или `cool cinematic top lighting`. Старайтесь описывать освещение, которое хотите получить, а не только повторять направление из радио-списка.

**Lighting Quick List** показывает готовые примеры. Набор примеров меняется при переключении модели: для `fbc` используются подсказки с описанием персонажа и света, для `fc` и `fcon` — общие подсказки по освещению. Выбранный пример передаётся в обработчик prompt вместе с уже введённым текстом.

**Added Prompt** добавляется к основному запросу при генерации. Значение по умолчанию — `best quality`. Оставьте его без изменений, если не хотите дополнительно задавать стиль или качество.

**Negative Prompt** задаёт признаки, которых модель должна избегать. По умолчанию: `lowres, bad anatomy, bad hands, cropped, worst quality`.

## Advanced options — параметры

Настройки находятся в сворачиваемом блоке **Advanced options**.

### Image Width и Image Height

Начальные значения — 512 × 512. Они задают рабочую ширину и высоту. Допустимый диапазон каждого измерения — 256–1024 пикселя с шагом 64. При загрузке Foreground эти поля подстраиваются автоматически, но их можно настроить вручную.

Размер влияет на детализацию, соотношение сторон, время расчёта и использование видеопамяти. Увеличение размера может привести к ошибке нехватки VRAM. Исходное изображение подгоняется под эти размеры центральным кадрированием, поэтому при несовпадении пропорций края исходника могут потеряться.

### Random и seed

По умолчанию **Random** выключен, а **Seed** равен `12345`. При выключенном Random используется введённый seed; повтор тех же настроек и seed позволяет получить более воспроизводимый результат.

Если включить **Random**, поле Seed скрывается, а перед запуском выбирается новое случайное начальное значение. Для нескольких вариантов базовый seed увеличивается на единицу для каждого следующего результата. Поэтому серия использует последовательность seed, а не один и тот же seed для всех картинок.

### Image Number

Диапазон — от 1 до 8, по умолчанию 1. Это количество последовательных генераций для одного и того же входного изображения. При значении больше 1 результаты показываются в промежуточной галерее по мере завершения. Время обработки и объём результатов растут вместе с числом вариантов.

### Steps

Число шагов диффузии, диапазон 1–100. По умолчанию 25 для `fc`/`fcon` и 20 для `fbc`; при переключении модели интерфейс устанавливает соответствующее значение. Больше шагов обычно означает больше вычислений и времени, но не гарантирует пропорционально лучшее изображение.

### CFG Scale

Сила следования текстовому запросу, диапазон 1–32. По умолчанию 2.0 для `fc`/`fcon` и 7.0 для `fbc`. Значение для `fbc` выше, потому что это отдельная схема модели; не следует считать, что значения CFG между моделями напрямую сравнимы.

### Lowres Denoise (for initial latent)

Диапазон 0.1–1.0, по умолчанию 0.9. Используется только моделями `fc` и `fcon`, когда выбран направленный градиент и он служит исходным изображением первого прохода. Настройка регулирует силу перерисовки этого начального изображения: более высокое значение означает более сильное изменение, а не обязательно лучший результат. Для `None (prompt only)` и для модели `fbc` параметр на генерацию не влияет.

### Highres Scale

Диапазон 1.0–3.0, по умолчанию 1.5. Задаёт масштаб второго, уточняющего прохода относительно Image Width и Image Height. Для результата размер округляется к кратному 64. Увеличение масштаба повышает итоговое разрешение и требования к памяти и времени.

### Highres Denoise

Диапазон 0.1–0.9, по умолчанию 0.5. Управляет силой изменения изображения во втором проходе высокого разрешения. Более высокое значение даёт модели больше свободы перерисовать детали; слишком сильное изменение может увести результат от изображения первого прохода. Этот этап выполняется всеми тремя моделями.

## Предпросмотр и результаты

Во время генерации верхнее окно показывает ход обработки и приблизительный preview. Preview декодируется облегчённым preview-декодером Fooocus.

Каждый результат дополнительно передаётся в общий журнал изображений Fooocus. Обычно файлы находятся в каталоге `outputs/<дата>/` и получают имя с префиксом `iclight_fc`, `iclight_fbc` или `iclight_fcon`, временем и случайной частью; расширение файла определяется настройкой формата вывода Fooocus.

В журнал передаются параметры генерации: модель, источник фона, seed, номер результата в серии, Steps, CFG Scale, Highres Scale, Highres Denoise и итоговое разрешение; для не-`fbc` также указывается Lowres Denoise. Для `fbc` записывается отметка о наличии загруженного фона или использовании синтетического фона. Запись также содержит prompt и negative prompt. 

## Практические примеры

### Портрет с мягким верхним светом без собственного фона

Выберите `fc` или `fcon`, задайте `Top Light`, напишите, например, `soft warm portrait lighting`, оставьте Image Number = 1 и сначала попробуйте значения по умолчанию. Если нужен другой рисунок света, попробуйте соседние направления.

### Перенести объект на собственный фон

Выберите `fbc`, загрузите объект в **Foreground**, нужное окружение — в **Background (fbc)**, а в **Lighting Preference — fbc** установите `Use Background Image`. В prompt опишите желаемый характер света и согласование объекта с окружением.

### Получить верхний свет именно с градиентным условием

Выберите `fbc` и `Top Light`. Код создаст вертикальный серый градиент и не использует Background как фон. Если нужен другой градиентный рисунок, выберите `Left Light`, `Right Light` или `Bottom Light`.

### Сравнить несколько вариантов

Оставьте Random выключенным, задайте подходящий seed и установите **Image Number** на 3. Будут созданы три варианта с seed, увеличивающимся на единицу. Запишите выбранную модель и параметры, чтобы при необходимости повторить результат.

## Устранение неполадок

- **Получился серый градиент вместо загруженного фона.** Вероятно, в `fbc` выбрано направление вроде `Top Light` или `Ambient`. Выберите `Use Background Image` и проверьте, что Background загружен.

- **Появилось предупреждение об отсутствующем Background.** Выбран `Use Background Image` или `Use Flipped Background Image`, но поле Background пустое. Загрузите изображение или выберите другой режим; без файла код использует `Ambient`.

- **Края объекта или фона обрезаны.** Исходник приводится к рабочим размерам центральным кадрированием. Попробуйте подобрать Image Width и Image Height ближе к пропорциям исходника.

- **Объект выглядит с ореолом или сохранил куски исходного фона.** Автоматическое удаление фона могло неточно выделить объект. Попробуйте более контрастный исходник с ясной границей объекта.

- **Появилась ошибка Out of VRAM.** Уменьшите Image Width/Height или Highres Scale; также можно уменьшить Image Number и запускать серию меньшими частями.

- **Генерация долго загружается при первом запуске.** В этот момент могут скачиваться веса модели и базовые компоненты. Дождитесь окончания загрузки и проверьте соединение, если прогресс не движется.
