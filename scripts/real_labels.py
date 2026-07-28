"""Hand-authored labels for the real dictations captured in history.json.

These are the only examples carrying the actual Qwen3-ASR output distribution:
lowercase starts, stutters, ASR mistranscriptions, and self-corrections that
arrive without a lexical cue. They are the test set the synthetic corpus cannot
substitute for, because a synthetic set can only validate the assumptions used
to generate it.

Every `edit` label satisfies the deletion-only invariant (see label_invariants).

Status meanings:
  keep    — fluent already; correct output is the input unchanged (passthrough)
  edit    — contains a real disfluency; `out` is the deletion-only cleaning
  ask     — needs the speaker's judgement; excluded until resolved
  drop    — not a dictation (ASR hallucination on noise, background TV audio,
            or screen text read back); would poison both training and eval
"""

# (raw, status, out_or_note)
LABELS = [
    # --- ASR hallucinating on silence/noise -------------------------------
    ("年轻人，别给他们。", "drop", "non-Latin hallucination"),
    ("जो तमाटी किस किस", "drop", "non-Latin hallucination"),
    ("ईज़ा त्यामाती किश किश", "drop", "non-Latin hallucination"),
    ("突然。", "drop", "non-Latin hallucination"),

    # --- background TV audio, not the speaker -----------------------------
    ("especialmente a conocerme.", "drop", "background TV"),
    ("Y ahí voy al terminar mi vida.", "drop", "background TV"),
    ("no es no es fácil para mí tampoco querida pero te", "drop", "background TV"),
    ("I said.", "drop", "background TV"),
    ("Rapapor, rapapor, ¿qué te pasó antes de", "drop", "background TV"),
    ("No era momento para ser tibio.", "drop", "background TV"),
    ("por eso perdóname por favor niérdala cómo me chaka la gente sin por", "drop", "background TV"),
    ("Pero yo en agüita la recupero.", "drop", "background TV"),
    ("Un vendedor es truco. Y usted no tiene dinero para pagarle.", "drop", "background TV"),
    ("somos lindos no hagas eso no te hagas caso vaya así pronto.", "drop", "background TV"),
    ("No mire, mi jefe, el comisario general Donato ya mire quiere verlo. Su jefe.", "drop", "background TV"),
    ("Eso es como misana fuera, tengo pana dije.", "drop", "background TV"),
    ("Sí a vos, al cap.", "drop", "background TV"),
    ("¿Qué pasa con Laura Martínez? ¿Usted quién es?", "drop", "background TV"),
    ("qué me importa qué son", "drop", "background TV"),
    ("no lo culpo igual.", "drop", "background TV"),
    ("Es verdad.", "drop", "background TV"),
    ("estamos en muchos partidos", "drop", "background TV"),
    ("Porque me ganas.", "drop", "background TV"),
    ("I FX artistas revelan el verdadero tamaño de la resurf.", "drop", "background TV"),
    ("jugando uno de los tres últimos.", "drop", "background TV"),
    ("Nosotras viajamos a ver qué tal.", "drop", "background TV"),

    # --- screen text / contact lists read back, not speech -----------------
    ("Pau David Uni Info Angel Ventana Pilar Garzáz Fernandez WhatsApp Laquita Felix Alcazar Casanova Jaime Ulla Sinergias Inmobiliarias Cumple Piso Alcazar Toledo-Murcia-Madrid Omniloy", "drop", "screen text"),
    ("keysay loaded tap to toggle quit Voice MacBook Pro Microphone (recommended Auto-detect Fn / Globe).", "drop", "keysay's own UI text"),
    ("Pablo Camprubi Pilar Garzás Fernandez WhatsApp Laquita Jaime Ulla Mar Pujadas Sinergias Inmobiliarias Cumple Piso Alcazar", "drop", "screen text"),
    ("Corridor Crew VFX GARBAGE MX PRS edreams kiko Por Ávila Release v0.2.0 Full Text Search - Hu x.com/MiguelMaestro Gemini 3.1 Pro Prev Full Text Search", "drop", "screen text"),
    ("kiko Release v0.2.0 Por Ávila Wikipedia x.com/MiguelMaestro endreams.es/travel/se", "drop", "screen text"),
    ("enriqueag26@gmail.com claude IA lol keysay paste Fn+V keysys", "drop", "screen text"),

    # --- genuine disfluencies: leading fillers ----------------------------
    ("Venga probando.", "edit", "probando."),
    ("vale probando uno dos tres.", "edit", "probando uno dos tres."),
    ("Vale, probando. Bien.", "edit", "probando. Bien."),
    ("bueno probando grabando", "edit", "probando grabando"),
    ("bueno probando a ver qué tal va esto.", "edit", "probando a ver qué tal va esto."),
    ("Bueno, probando un dos tres a ver qué tal va esto.", "edit", "probando un dos tres a ver qué tal va esto."),
    ("vale vamos a testear si esto lo pilla bien.", "edit", "vamos a testear si esto lo pilla bien."),
    ("Venga, ¿y esto ahora bien?", "edit", "¿y esto ahora bien?"),
    ("vale le doy el botón esto empieza perfecto y ahora lo voy a soltar.", "edit",
     "le doy el botón esto empieza perfecto y ahora lo voy a soltar."),
    ("Bueno el WhatsApp que me dijiste que lo reservaste por WhatsApp.", "edit",
     "el WhatsApp que me dijiste que lo reservaste por WhatsApp."),
    ("Pues me puedes compartir el contacto, por favor.", "edit",
     "me puedes compartir el contacto, por favor."),
    ("Ah, pues por número de WhatsApp me lo mandas, luego puedes compartir el contacto.", "edit",
     "por número de WhatsApp me lo mandas, luego puedes compartir el contacto."),
    ("Bueno no pero casi porque ahora en vez de Taipei era 80 words per minute ahora puedo hablar a unas 200 mucho más rápido y eso me hace ser el más cool del mundo.", "edit",
     "no pero casi porque ahora en vez de Taipei era 80 words per minute ahora puedo hablar a unas 200 mucho más rápido y eso me hace ser el más cool del mundo."),

    # --- genuine disfluencies: stutters and repetitions --------------------
    ("esto de el puesto de kadence puede estar bien no sé si si me cuadra.", "edit",
     "esto de el puesto de kadence puede estar bien no sé si me cuadra."),
    ("Because we didn't manage to make it work just yet, so mention that that training had to be done with PEFT.", "edit",
     "Because we didn't manage to make it work just yet, so mention that training had to be done with PEFT."),
    ("Claude, Claude sí todo con mi app.", "edit", "Claude sí todo con mi app."),

    # --- genuine disfluencies: self-corrections ---------------------------
    ("la reunión la quiero poner mañana a las cinco no espera a las cuatro.", "edit",
     "la reunión la quiero poner mañana a las cuatro."),
    ("Create an agents.md, no sorry, a cloud.md. That's gonna explain how to do the whole process. Always by creating PRs and merging those PRs. You are not allowed to commit code directly to main. You have to create a PR and merge it directly yourself.", "edit",
     "Create a cloud.md. That's gonna explain how to do the whole process. Always by creating PRs and merging those PRs. You are not allowed to commit code directly to main. You have to create a PR and merge it directly yourself."),
    # Long, multi-disfluency: leading fillers + "de de" stutter + numeric
    # retraction ("no perdón no 180 no 200") + stray pronouns. The richest
    # real example in the set.
    ("vale perfecto pues le quiero decir al tío de de kadence que voy a aplicar al puesto que espero llegar a los 180 mínimo con la oferta no perdón no 180 no 200 con la oferta y que tengo también una oferta de VP de Engineering de GitLab a la que a lo mejor veo que él me interesa más si no llega él el dinero que quiero.", "edit",
     "le quiero decir al tío de kadence que voy a aplicar al puesto que espero llegar a los 200 con la oferta y que tengo también una oferta de VP de Engineering de GitLab a la que a lo mejor veo que me interesa más si no llega el dinero que quiero."),
    # Cue-less false start: "acabo de tomar pulsar" — no "no"/"perdón" marker.
    ("vale probando acabo de tomar pulsar el botón y de ahora que está grabando lo cual tiene sentido y parece aquí que ya ha tomado la imagen y ahora lo suelto y era rápido", "edit",
     "probando acabo de pulsar el botón y ahora que está grabando lo cual tiene sentido y parece aquí que ya ha tomado la imagen y ahora lo suelto y era rápido"),
    ("te lo dijese, ¿no? Sacando a Dogo en la mañana se me torció el pie, me dolía bastante, pero no no pensé demasiado, la verdad. Volvía a casa caminando con él hasta corriendo un poquito y luego se me enfrió y me empezó a doler bastante más. Ahora estoy caminando por la casa con un bastón, me ha dicho mi madre que vaya al fisio y se me ha ocurrido que voy a aprovechar para ir al que me recomendaste tú.", "edit",
     "te lo dijese, ¿no? Sacando a Dogo en la mañana se me torció el pie, me dolía bastante, pero no pensé demasiado, la verdad. Volvía a casa caminando con él hasta corriendo un poquito y luego se me enfrió y me empezó a doler bastante más. Ahora estoy caminando por la casa con un bastón, me ha dicho mi madre que vaya al fisio y se me ha ocurrido que voy a aprovechar para ir al que me recomendaste tú."),
    ("Help me. I need you to help me justify three resources for a public tender. There's gonna be a project manager and two developers. They can maybe be integrations or developer relations or whatever. And for this tender, Accenture is gonna be integrating my transcription software, which is a medical transcriber with CE mark. And Accenture is gonna be taking our software and integrating it with the Madrid's Madrid's primary attention center. This project lasts three months total. It's just a pilot, and I need to justify these three people working full time with Accenture on it.", "edit",
     "Help me. I need you to help me justify three resources for a public tender. There's gonna be a project manager and two developers. They can maybe be integrations or developer relations or whatever. And for this tender, Accenture is gonna be integrating my transcription software, which is a medical transcriber with CE mark. And Accenture is gonna be taking our software and integrating it with the Madrid's primary attention center. This project lasts three months total. It's just a pilot, and I need to justify these three people working full time with Accenture on it."),
    ("Create a new feature on advanced settings that's called a developer mode that's gonna allow me to see the system logs. So in case there is any error or any problem, I can see it on the logs. And also whenever just we have regular usage of the application, I can see that as well.", "edit",
     "Create a new feature on advanced settings that's called a developer mode that's gonna allow me to see the system logs. So in case there is any error or any problem, I can see it on the logs. And also whenever we have regular usage of the application, I can see that as well."),

    # --- already fluent: passthrough --------------------------------------
    ("y hola.", "keep", ""),
    ("It comes with a gift.", "keep", ""),
    ("I'm gonna start using it more often.", "keep", ""),
    ("Es que en el fondo es más rápido que estar escribiendo.", "keep", ""),
    ("y ahí viene el texto bien formateado todo.", "keep", ""),
    ("Update the readme.", "keep", ""),
    ("Don't say this.", "keep", ""),
    ("Sí, la verdad es que sí, eso me estresa bastante, ya lo sabes.", "keep", ""),
    ("lo más", "keep", ""),
    ("Y yo te amo a ti, kiss kiss.", "keep", ""),
    ("sí", "keep", ""),
    ("I'm pretty creative y soy el más cool del mundo, sí.", "keep", ""),
    ("Perfecto. Este sábado no podría, pero si no lo hacemos la siguiente no pasa nada.", "keep", ""),
    ("Cloud Code.", "keep", ""),
    ("sí todo con mi app", "keep", ""),
    ("Le tengo que hacer a lo mejor un par de cambios, pero creo que con esto lo tengo. El wuuju tuyo, por ejemplo, a ver si me lo pilla bien.", "keep", ""),
    ("¿Tú la hiciste online o la hiciste allí con ellos en persona?", "keep", ""),
    ("lo estoy usando además como con la televisión de fondo haciendo muchísimo ruido y va perfecto sin problemas.", "keep", ""),
    ("¿Por qué es una diferente?", "keep", ""),
    ("No cuenta cómo iba esto, porque soy yo el que está pensando y se está escribiendo lo que yo digo.", "keep", ""),
    ("Sí, porque cuando escribimos pensamos más y cuando hablamos lo hacemos más directo.", "keep", ""),
    ("Aparte, cuando transcribe esto, pone todas las tildes, pone comas, entonces se nota más, porque de normal nunca hacemos eso nosotros.", "keep", ""),
    ("Siento que está bien porque como que nos va a forzar a leer más texto escrito de una manera más perfecta.", "keep", ""),
    ("es el punto final sí se nota mucho por eso.", "keep", ""),
    ("El punto es.", "keep", ""),
    ("esto.", "keep", ""),
    ("Probando un dos tres.", "keep", ""),
    ("dos tres cuatro.", "keep", ""),
    ("Es un sitio bastante curioso, la verdad, mola mucho.", "keep", ""),
    ("Corridor Crew es una página web muy chula.", "keep", ""),
    ("Let's add the delay to keysay, and remember to show the model name on the settings view on the VLM section.", "keep", ""),
    ("en la ciudad de Madrid.", "keep", ""),
    ("Hola, probando. ¿Cómo estás? Soy un dos tres.", "keep", ""),
    ("Hola, probando un dos tres. ¿Cómo estás hoy?", "keep", ""),
    ("Hola hola vamos a probar con esto.", "keep", ""),
    ("Los mensajes transcritos son los mejores.", "keep", ""),
    ("Gracias amor.", "keep", ""),
    ("Tú piensa que el tuyo, pues no lo puedo leer. Tengo que estar escuchándolo y no lo puedo escuchar a lo mejor en público porque hace ruido. Pero el mío, sin embargo, sí que lo lees directamente y encima lo lees más rápido de lo que lo escucharías. Así que simplemente es mejor.", "keep", ""),

    # --- your call needed -------------------------------------------------
    ("Probarando un dos tres.", "ask",
     "'Probarando' is an ASR mistranscription of 'Probando', not a disfluency. Deletion cannot fix it. Keep as-is, or should the corrector repair ASR errors too? That would break the deletion-only contract."),
    ("Sí, mira, ves cómo es capaz de ver lo que has escrito tú, pues lo tiene como contexto y me puede entender esa palabra y transcribirla un poquito mejor.", "ask",
     "'mira' and 'pues' — filler, or genuinely addressing your listener? Removing both gives: 'Sí, ves cómo es capaz de ver lo que has escrito tú, lo tiene como contexto...'"),
    ("A ver, quiero decir es mi voz, es lo que estoy diciendo yo de todas maneras. Lo único que lo escribe rápido y bien escrito.", "ask",
     "'A ver' is a filler not currently in the gate's cue list. 'quiero decir' reads as genuine clarification here, not a retraction."),
    ("Mira, ahí que lo he hecho de dos, por ejemplo, no ha puesto un espacio y ha empezado la siguiente con mayúscula y se ha hecho ese efecto raro.", "ask",
     "Leading 'Mira,' — filler or address?"),
    ("A ver, espera, dame un segundo. Probando un dos tres.", "ask",
     "'A ver, espera, dame un segundo' is real speech to a person, but functions as preamble. Delete it, or keep?"),
    ("Oye, no me has dado el número del fisio que estaba al lado de casa. Envíamelo, por fa.", "ask",
     "'Oye,' addresses the listener. Filler or content?"),
    ("Hola hola probando qué tal estás.", "ask",
     "'Hola hola' — natural greeting repetition or a stutter to collapse?"),
    ("vale probando un dos tres a ver el m cinco cómo va de bien a lo bueno que es víctor wembanyama jugando baloncesto", "ask",
     "Leading 'vale' is clearly a filler, but 'a lo bueno que es' looks like an ASR garble of 'a lo bueno que es'/'lo bueno que es'. Unclear what you said."),
    ("dámeme.", "ask", "ASR artifact or something you actually said?"),
    ("Los God es muy bueno.", "ask", "Likely an ASR mistranscription of a name. What was it?"),
    ("la ci", "ask", "Truncated fragment — cut off recording, or a real partial utterance?"),
]
