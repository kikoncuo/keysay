"""Held-out evaluation set: realistic dictation scenarios.

Deliberately NOT produced by the same generator as the training corpus. If one
model writes both, the eval measures how well the student absorbed the
teacher's habits and any blind spot they share stays invisible. These are
hand-authored so the failure modes are independent.

Scenarios are what keysay is actually used for — a message to a partner, a work
request, dictating instructions to a coding agent, an errand, a medical
appointment — not microphone tests.

Distribution targets, measured from real ASR output:
  ~33% lowercase-initial, ~8% no final punctuation, median ~8 words with a long
  tail past 40, ~50% Spanish, ~50% needing no edit at all.

Each entry is (input, output, tag). output == input means passthrough.
"""

# --- passthrough: fluent messages that must survive untouched ---------------
# Half of real dictation needs nothing done to it. Over-editing here is the
# failure users notice, because they cannot see what was removed.
CLEAN = [
    ("Te dejo la cena hecha en la nevera, solo hay que calentarla.", "partner_es"),
    ("¿Puedes recoger tú a los niños hoy? Salgo tarde de la oficina.", "partner_es"),
    ("Ya he pagado la factura de la luz, no te preocupes.", "partner_es"),
    ("Llego sobre las nueve, cenamos cuando llegue.", "partner_es"),
    ("me he dejado el cargador en tu coche, ¿me lo puedes traer mañana?", "partner_es"),
    ("El fisio me ha dicho que vuelva la semana que viene.", "medical_es"),
    ("Tengo cita con el dentista el jueves a las cinco y media.", "medical_es"),
    ("La receta la puedes recoger en cualquier farmacia.", "medical_es"),
    ("Necesito los resultados de la analítica antes de la consulta.", "medical_es"),
    ("Confírmame si puedes venir a la reunión del martes por la mañana.", "work_es"),
    ("He subido el informe a la carpeta compartida del equipo.", "work_es"),
    ("El cliente quiere mover la entrega a mediados de marzo.", "work_es"),
    ("Mándame el presupuesto actualizado cuando lo tengas listo.", "work_es"),
    ("hemos cerrado el trimestre por encima del objetivo previsto", "work_es"),
    ("La reunión se ha movido a la sala grande de la segunda planta.", "work_es"),
    ("Añade un botón de exportar en la pantalla de ajustes avanzados.", "code_es"),
    ("Revisa el pull request cuando tengas un momento, no corre prisa.", "code_es"),
    ("El despliegue de producción se hace los domingos por la noche.", "code_es"),
    ("compra pan, leche y algo para el desayuno de mañana", "errand_es"),
    ("El paquete llega mañana entre las diez y las doce.", "errand_es"),
    ("He reservado mesa para cuatro a las nueve y media.", "errand_es"),
    ("¿Sabes si la tintorería abre los sábados por la tarde?", "errand_es"),
    ("El vuelo sale a las seis y cuarto, hay que salir de casa a las cuatro.", "travel_es"),
    ("Ya he hecho el check-in online para los dos.", "travel_es"),
    ("I'll be there in about twenty minutes, traffic is bad.", "partner_en"),
    ("Can you pick up something for dinner on your way home?", "partner_en"),
    ("i left the keys on the kitchen counter next to the fruit bowl", "partner_en"),
    ("The appointment is on Thursday at half past four.", "medical_en"),
    ("Bring your insurance card and photo identification to the first visit.", "medical_en"),
    ("I've pushed the branch, it's ready for review whenever you get a chance.", "code_en"),
    ("Add a developer mode toggle under advanced settings that shows the logs.", "code_en"),
    ("Update the readme to mention the new environment variable.", "code_en"),
    ("the migration finished with no downtime which is a relief", "code_en"),
    ("Please confirm you received the signed contract this morning.", "work_en"),
    ("We closed forty tickets this sprint, best one so far this quarter.", "work_en"),
    ("The quarterly numbers are in the shared drive under finance.", "work_en"),
    ("Let's move the standup to nine thirty so people can join from home.", "work_en"),
    ("I've booked the conference room for two hours on Wednesday.", "work_en"),
    ("Shipping costs are calculated at checkout, not before.", "errand_en"),
    ("Registration closes at midnight on the thirtieth, don't forget.", "errand_en"),
]

# --- passthrough traps: cue words used literally ----------------------------
# Every one of these contains something the cleaner treats as a filler or a
# retraction marker, used in its ordinary sense. Deleting any of it is wrong.
TRAPS = [
    ("No puedo ir mañana, tengo médico a primera hora.", "trap_no"),
    ("El paquete no ha llegado todavía, ya han pasado cinco días.", "trap_no"),
    ("No sé si el informe está terminado, pregúntale a Marta.", "trap_no"),
    ("La entrada vale veinticinco euros con la cena incluida.", "trap_vale"),
    ("¿Cuánto vale el envío a Canarias?", "trap_vale"),
    ("No vale la pena discutir por eso ahora.", "trap_vale"),
    ("Es un restaurante muy bueno, te va a encantar.", "trap_bueno"),
    ("El resultado del análisis fue bueno, todo dentro de lo normal.", "trap_bueno"),
    ("Mira el contrato que te mandé y me dices qué te parece.", "trap_mira"),
    ("Espera mi llamada sobre las seis, antes no puedo.", "trap_espera"),
    ("Oye una cosa, ¿al final vamos el sábado o no?", "trap_oye"),
    ("Quedó todo muy claro en el correo de la semana pasada.", "trap_claro"),
    ("Le pedí perdón por llegar tarde a la cena.", "trap_perdon"),
    ("Como no contestaba al teléfono, le dejé un mensaje de voz.", "trap_como"),
    ("Es mejor esperar a que confirmen el presupuesto antes de firmar.", "trap_mejor"),
    ("Podemos usar la sala pequeña en vez de la grande.", "trap_envezde"),
    ("No es un error, más bien una limitación del sistema.", "trap_masbien"),
    ("El plazo termina el viernes, es decir, en tres días.", "trap_esdecir"),
    ("I like the second design much better than the first one.", "trap_like"),
    ("It looks like the deployment finished cleanly this time.", "trap_like"),
    ("She isn't feeling well enough to travel this week.", "trap_well"),
    ("You handled that difficult call really well.", "trap_well"),
    ("The results were actually better than we forecast.", "trap_actually"),
    ("I actually prefer the older interface, it was faster.", "trap_actually"),
    ("Wait for the CI run to pass before merging anything.", "trap_wait"),
    ("The wait time at the clinic was over an hour.", "trap_wait"),
    ("Send the summary instead of the full report.", "trap_instead"),
    ("Bring a jacket or maybe an umbrella, it looks like rain.", "trap_ormaybe"),
    ("There is no parking available anywhere near the venue.", "trap_no_en"),
    ("The server was down, so we postponed the demo until Friday.", "trap_so"),
    ("The API is basically a thin wrapper over the database.", "trap_basically"),
    ("Do you know whether the contract was countersigned yet?", "trap_youknow"),
    ("I'd rather present on Thursday than on Monday.", "trap_rather"),
    ("The server literally ran out of disk space overnight.", "trap_literally"),
    ("Anyway, the report is finished and already uploaded.", "trap_anyway"),
    ("Make it clear in the email that the deadline cannot move.", "trap_makeit"),
]

# --- leading filler ---------------------------------------------------------
LEADING = [
    ("vale pues te llamo cuando salga del trabajo.", "te llamo cuando salga del trabajo.", "es"),
    ("bueno al final no voy a poder ir el sábado.", "al final no voy a poder ir el sábado.", "es"),
    ("venga mándame la dirección y nos vemos allí.", "mándame la dirección y nos vemos allí.", "es"),
    ("oye ¿has visto mi cargador por algún sitio?", "¿has visto mi cargador por algún sitio?", "es"),
    ("a ver necesito que me confirmes la hora de la reunión.", "necesito que me confirmes la hora de la reunión.", "es"),
    ("pues nada, quedamos el viernes entonces.", "nada, quedamos el viernes entonces.", "es"),
    ("o sea que el pedido llega la semana que viene.", "que el pedido llega la semana que viene.", "es"),
    ("Vale, he reservado mesa para cuatro.", "he reservado mesa para cuatro.", "es"),
    ("Bueno, ya he hablado con el fisio y me da cita el jueves.", "ya he hablado con el fisio y me da cita el jueves.", "es"),
    ("um can you send me the invoice again please", "can you send me the invoice again please", "en"),
    ("so I think we should ship this on Friday.", "I think we should ship this on Friday.", "en"),
    ("basically the tests are passing now on the new branch.", "the tests are passing now on the new branch.", "en"),
    ("like I said the deadline hasn't moved.", "I said the deadline hasn't moved.", "en"),
    ("uh remind me to call the insurance company tomorrow.", "remind me to call the insurance company tomorrow.", "en"),
]

# --- word doubling ----------------------------------------------------------
DOUBLING = [
    ("no sé si si me va a dar tiempo a llegar.", "no sé si me va a dar tiempo a llegar.", "es"),
    ("creo que que se ha quedado sin batería el móvil.", "creo que se ha quedado sin batería el móvil.", "es"),
    ("tengo que que pasar por la farmacia antes de las ocho.", "tengo que pasar por la farmacia antes de las ocho.", "es"),
    ("el el informe lo mando esta tarde sin falta.", "el informe lo mando esta tarde sin falta.", "es"),
    ("mándame la la dirección exacta por favor.", "mándame la dirección exacta por favor.", "es"),
    ("please make sure that that the backup ran last night.", "please make sure that the backup ran last night.", "en"),
    ("I need to to finish this before the call at four.", "I need to finish this before the call at four.", "en"),
    ("we should should probably test it on staging first.", "we should probably test it on staging first.", "en"),
    ("the the deployment failed because of a missing variable.", "the deployment failed because of a missing variable.", "en"),
]

# --- self-correction, cued --------------------------------------------------
CORRECTIONS = [
    ("la reunión la pongo a las cinco no espera a las cuatro.", "la reunión la pongo a las cuatro.", "es"),
    ("necesito tres cajas, no perdón, cinco cajas.", "necesito cinco cajas.", "es"),
    ("quedamos el jueves, no, mejor el viernes.", "quedamos el viernes.", "es"),
    ("son cuarenta euros, espera, cincuenta euros con el envío.", "son cincuenta euros con el envío.", "es"),
    ("reserva para seis personas, no, para ocho personas.", "reserva para ocho personas.", "es"),
    ("llego a las siete, bueno, mejor a las siete y media.", "llego a las siete y media.", "es"),
    ("mándalo a mi correo, no, mejor por WhatsApp.", "mándalo por WhatsApp.", "es"),
    ("Create an agents file, no sorry, a claude file.", "Create a claude file.", "en"),
    ("let's meet at three, actually, make it four instead.", "let's meet at four instead.", "en"),
    ("deploy to staging, no wait, deploy to production.", "deploy to production.", "en"),
    ("it costs about fifty dollars, sorry, sixty dollars with tax.", "it costs about sixty dollars with tax.", "en"),
    ("use the GET method, no, use POST.", "use POST.", "en"),
    ("book it for Tuesday, or maybe Wednesday would be better.", "book it for Wednesday would be better.", "en"),
]

# --- cue-less false start ---------------------------------------------------
# The speaker abandons a phrase with no "no"/"perdón" marker at all. This is the
# class the shipped model missed entirely on real input.
FALSE_STARTS = [
    ("acabo de tomar pulsar el botón y ya está grabando.", "acabo de pulsar el botón y ya está grabando.", "es"),
    ("te lo mando te lo envío esta tarde por correo.", "te lo envío esta tarde por correo.", "es"),
    ("voy a llamar mejor le escribo un mensaje.", "mejor le escribo un mensaje.", "es"),
    ("he reservado he pedido cita para el martes.", "he pedido cita para el martes.", "es"),
    ("necesito comprar tengo que pasar por el súper.", "tengo que pasar por el súper.", "es"),
    ("I was going to call let me just send you a message.", "let me just send you a message.", "en"),
    ("we could deploy let's wait until Monday to be safe.", "let's wait until Monday to be safe.", "en"),
    ("can you check could you just confirm the address for me.", "could you just confirm the address for me.", "en"),
]

# --- long rambling ----------------------------------------------------------
LONG = [
    ("bueno te cuento lo que ha pasado hoy con el tema del fisio porque al final "
     "fui a la cita de las cinco y me dijo que tengo que hacer unos ejercicios en "
     "casa todos los días durante dos semanas y luego volver para que me vea otra "
     "vez y me diga si tengo que seguir o si ya está, o sea que nada, que voy a "
     "estar un par de semanas con esto.",
     "te cuento lo que ha pasado hoy con el tema del fisio porque al final "
     "fui a la cita de las cinco y me dijo que tengo que hacer unos ejercicios en "
     "casa todos los días durante dos semanas y luego volver para que me vea otra "
     "vez y me diga si tengo que seguir o si ya está, que nada, que voy a "
     "estar un par de semanas con esto.", "es"),
    ("vale entonces lo que necesito es que añadas una pantalla nueva en los ajustes "
     "avanzados que se llame modo desarrollador y que me deje ver los logs del "
     "sistema para que cuando haya cualquier error o cualquier problema pueda "
     "verlo ahí directamente sin tener que abrir la consola.",
     "entonces lo que necesito es que añadas una pantalla nueva en los ajustes "
     "avanzados que se llame modo desarrollador y que me deje ver los logs del "
     "sistema para que cuando haya cualquier error o cualquier problema pueda "
     "verlo ahí directamente sin tener que abrir la consola.", "es"),
    ("so the plan for the weekend is that everyone meets at the park around noon or "
     "maybe one o'clock would be better so people have time to eat lunch first and "
     "then we can walk over to the museum together because the exhibition closes at "
     "six and I don't want us to be rushing at the end.",
     "the plan for the weekend is that everyone meets at the park around one o'clock would be better so people have time to eat lunch first and "
     "then we can walk over to the museum together because the exhibition closes at "
     "six and I don't want us to be rushing at the end.", "en"),
    ("I need you to help me justify three resources for a public tender there's "
     "gonna be a project manager and two developers and for this tender Accenture "
     "is gonna be integrating our transcription software which is a medical "
     "transcriber with CE mark into the Madrid's Madrid's primary care network and "
     "the project lasts three months total so it's just a pilot.",
     "I need you to help me justify three resources for a public tender there's "
     "gonna be a project manager and two developers and for this tender Accenture "
     "is gonna be integrating our transcription software which is a medical "
     "transcriber with CE mark into the Madrid's primary care network and "
     "the project lasts three months total so it's just a pilot.", "en"),
]


def all_pairs():
    """Return [(input, output, tag)] for the whole eval set."""
    out = []
    for text, tag in CLEAN:
        out.append((text, text, f"clean_{tag}"))
    for text, tag in TRAPS:
        out.append((text, text, f"clean_{tag}"))
    for group, name in ((LEADING, "leading_filler"), (DOUBLING, "word_doubling"),
                        (CORRECTIONS, "correction"), (FALSE_STARTS, "false_start"),
                        (LONG, "long_rambling")):
        for raw, clean, lang in group:
            out.append((raw, clean, f"{name}_{lang}"))
    return out
