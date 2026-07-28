"""Held-out evaluation set: rambling dictation -> concise message.

Hand-authored, deliberately not produced by the generator that makes the
training data. When one model writes both, the eval measures how well the
student absorbed the teacher's habits and any blind spot they share stays
invisible.

Names are preserved verbatim in every reference. A model cannot know which
spelling of a proper noun is correct, and one trained to "fix" names will
confidently corrupt correct ones. Name corrections belong in keysay's existing
per-user replacement list (`Config.apply_replacements`), not in the model.

`already_tight` entries matter as much as the rambling ones: they are inputs
that need almost nothing done to them. Without them a model trained to compress
will compress everything, including messages that were already fine.

Each entry is (raw, concise, tag).
"""

# --- meta-narration preamble: "I wanted to tell X to ..." -> direct address --
META = [
    ("hey so I wanted to tell Laura to review her last pr about the the the latest bug "
     "we saw about the thing the thing that Luis reported about the duplicated texts",
     "Hey Laura! Please review the last PR about the duplicated text Luis reported.", "en"),
    ("okay so I need to ask Marta if she can send me the invoice from last month "
     "because I think I never got it and I need it for the accounting stuff",
     "Marta, could you send me last month's invoice? I don't think it ever arrived and I need it for accounting.", "en"),
    ("um I was going to say to David that the meeting the meeting we had on tuesday "
     "needs to move because I have a conflict with the dentist thing",
     "David, we need to move Tuesday's meeting — I have a dentist appointment.", "en"),
    ("quería decirle a Carmen que me mande los apuntes del tema cuatro cuando pueda "
     "que los necesito para el examen",
     "Carmen, mándame los apuntes del tema 4 cuando puedas, los necesito para el examen.", "es"),
    ("bueno pues iba a comentarle a Javier que el el informe ese que me pidió "
     "ya está subido a la carpeta compartida",
     "Javier, el informe que me pediste ya está en la carpeta compartida.", "es"),
    ("o sea lo que quiero es decirle a mamá que no hace falta que venga "
     "el sábado porque al final vamos nosotros a su casa",
     "Mamá, no hace falta que vengas el sábado, al final vamos nosotros a tu casa.", "es"),
]

# --- repetition loops and stalling -----------------------------------------
REPETITION = [
    ("so the the the deployment failed again on on the staging server and I think "
     "it's the same the same issue with the environment variable thing",
     "The deployment failed again on staging — I think it's the same environment variable issue.", "en"),
    ("can you can you check whether the the backup ran last night because "
     "I I didn't get the confirmation email",
     "Can you check whether the backup ran last night? I didn't get the confirmation email.", "en"),
    ("necesito que que me confirmes si la la reunión sigue en pie para el martes "
     "porque no no me ha llegado la invitación",
     "¿Sigue en pie la reunión del martes? No me ha llegado la invitación.", "es"),
    ("el el pedido ese de las cajas de guantes creo que creo que no ha salido todavía "
     "del del almacén",
     "Creo que el pedido de las cajas de guantes todavía no ha salido del almacén.", "es"),
]

# --- buried lede: the actual request arrives late ---------------------------
BURIED = [
    ("so I was looking at the analytics dashboard this morning and I noticed some weird "
     "stuff in the numbers and I checked the logs and anyway the point is we need to "
     "roll back yesterday's release",
     "We need to roll back yesterday's release — the analytics numbers look wrong and the logs confirm it.", "en"),
    ("I've been thinking about the whole onboarding flow and how new users get confused "
     "at the second step and I looked at some other products and basically "
     "can we add a progress bar",
     "Can we add a progress bar to onboarding? New users get confused at the second step.", "en"),
    ("estuve mirando lo del seguro y llamé a la aseguradora y estuve como media hora "
     "esperando y bueno el caso es que necesito que me pases el número de póliza",
     "Necesito el número de póliza — he estado llamando a la aseguradora y me lo piden.", "es"),
    ("he estado dándole vueltas a lo del viaje y mirando vuelos y hoteles y tal "
     "y al final lo que te quería preguntar es si puedes pedir los días libres en agosto",
     "¿Puedes pedir los días libres en agosto? Estoy mirando vuelos para el viaje.", "es"),
]

# --- multiple topics in one ramble -----------------------------------------
MULTI = [
    ("okay so two things um first the client wants the delivery moved to march "
     "and second we still need two more signatures on the contract before we can send it",
     "Two things: the client wants delivery moved to March, and we still need two more signatures on the contract.", "en"),
    ("necesito que hagas un par de cosas eh una es mandarle el presupuesto a Pilar "
     "y otra es confirmar la sala para el jueves",
     "Dos cosas: manda el presupuesto a Pilar y confirma la sala para el jueves.", "es"),
    ("so remember to bring the laptop charger and also the badge and I think "
     "the parking pass too because otherwise you can't get into the garage",
     "Bring the laptop charger, your badge, and the parking pass — you can't get into the garage without it.", "en"),
]

# --- trailing self-correction inside a ramble -------------------------------
CORRECTION = [
    ("hey can you book the room for tuesday no wait wednesday at ten "
     "for the the quarterly review thing",
     "Can you book the room for Wednesday at 10 for the quarterly review?", "en"),
    ("necesito cinco cajas no perdón ocho cajas de guantes de nitrilo "
     "para el almacén de Toledo",
     "Necesito 8 cajas de guantes de nitrilo para el almacén de Toledo.", "es"),
    # "tell Ana" is a relay — the message belongs to the reader, not Ana.
    # The earlier reference re-addressed it, which the relay detector missed
    # because it only matched "tell X that/to" and not "tell X <noun phrase>".
    ("tell Ana the budget is forty thousand no sorry fifty thousand "
     "for the pilot phase",
     "Tell Ana the budget for the pilot phase is 50,000.", "en"),
    ("el vuelo sale a las seis y cuarto no espera a las siete y cuarto "
     "así que salimos de casa a las cinco",
     "El vuelo sale a las 7:15, salimos de casa a las 5.", "es"),
]

# --- relay: speaker asks the reader to pass something to a third party -------
# The message belongs to the reader, not the named person. Re-addressing it
# ("Carmen, ...") sends it to the wrong recipient. Every entity survives that
# mistake, so only a dedicated check catches it. Paired here with compose-to
# cases so the distinction is measured, not assumed.
RELAY = [
    ("oye dile a carmen que he dejado las llaves de casa en el mueble de la entrada "
     "bajo el jarrón azul que no se olvide de cerrar con llave",
     "Dile a Carmen que he dejado las llaves en el mueble de la entrada, bajo el jarrón azul, "
     "y que no se olvide de cerrar con llave.", "es"),
    ("dile a marcos que ya he reservado la pista de pádel para el viernes a las siete "
     "y media pero que me tiene que confirmar si viene su hermano",
     "Dile a Marcos que he reservado la pista de pádel el viernes a las 19:30, "
     "pero que me confirme si viene su hermano.", "es"),
    ("hola carla dile a dani que ya he enviado el paquete por mensajería "
     "y que llegará el jueves",
     "Carla, dile a Dani que ya he enviado el paquete y que llegará el jueves.", "es"),
    ("um can you tell Mark that the project sync moved to tomorrow at ten "
     "because I have a conflict",
     "Can you tell Mark the project sync moved to tomorrow at 10? I have a conflict.", "en"),
    ("please ask Priya to book the train from London to Edinburgh for June eighth",
     "Please ask Priya to book the train from London to Edinburgh on June 8.", "en"),
    ("so tell sarah to check the film rights for that new book because "
     "I think it would make a great movie",
     "Tell Sarah to check the film rights for that book — I think it would make a great movie.", "en"),
    # compose-to counterparts: direct address IS correct here
    ("quería decirle a Carmen que revise el informe cuando pueda",
     "Carmen, revisa el informe cuando puedas.", "es"),
    ("I wanted to tell Laura that the checkout tests are still failing in Safari",
     "Hey Laura! The checkout tests are still failing in Safari.", "en"),
]


# --- already concise: must survive nearly untouched -------------------------
# A model trained only on rambling learns to compress unconditionally. These
# are the guard against it mangling messages that were already fine.
ALREADY_TIGHT = [
    ("Can you review the PR when you get a chance?",
     "Can you review the PR when you get a chance?", "en"),
    ("The meeting moved to Thursday at three.",
     "The meeting moved to Thursday at three.", "en"),
    ("I've booked the room for two hours on Wednesday.",
     "I've booked the room for two hours on Wednesday.", "en"),
    ("Please confirm you received the signed contract.",
     "Please confirm you received the signed contract.", "en"),
    ("Bring your insurance card to the appointment.",
     "Bring your insurance card to the appointment.", "en"),
    ("The deployment finished without errors.",
     "The deployment finished without errors.", "en"),
    ("Te mando el presupuesto actualizado esta tarde.",
     "Te mando el presupuesto actualizado esta tarde.", "es"),
    ("La reunión se ha movido al martes a las diez.",
     "La reunión se ha movido al martes a las 10.", "es"),
    ("¿Puedes recoger tú a los niños hoy?",
     "¿Puedes recoger tú a los niños hoy?", "es"),
    ("He reservado mesa para cuatro a las nueve.",
     "He reservado mesa para 4 a las 9.", "es"),
    ("El informe trimestral ya está en la carpeta compartida.",
     "El informe trimestral ya está en la carpeta compartida.", "es"),
    ("Necesito los datos de facturación para cerrar el mes.",
     "Necesito los datos de facturación para cerrar el mes.", "es"),
]

# --- long rambles -----------------------------------------------------------
LONG = [
    ("bueno te cuento porque esto es un poco lío resulta que fui al fisio el jueves "
     "y me dijo que tengo que hacer unos ejercicios en casa todos los días durante "
     "dos semanas y luego volver para que me vea otra vez y me diga si sigo o si ya "
     "está entonces lo que necesito es que me acompañes a la cita del jueves que viene "
     "porque no puedo conducir",
     "¿Me acompañas a la cita del fisio el jueves que viene? No puedo conducir. "
     "Tengo que hacer ejercicios en casa dos semanas y luego revisión.", "es"),
    ("okay so I need you to help me with the tender thing there's going to be a project "
     "manager and two developers and Accenture is going to integrate our transcription "
     "software which is the medical one with CE mark into the Madrid primary care network "
     "and it lasts three months total it's just a pilot",
     "I need help justifying three resources for the tender: a project manager and two "
     "developers. Accenture will integrate our CE-marked medical transcription software "
     "into the Madrid primary care network. Three months, pilot only.", "en"),
    ("a ver lo que pasa es que el cliente nos ha pedido cambiar la fecha de entrega "
     "otra vez y ya es la tercera vez que la cambian y claro eso nos descuadra todo "
     "el calendario del equipo así que necesito que hablemos mañana para replanificar",
     "El cliente ha cambiado la fecha de entrega otra vez, la tercera. Nos descuadra "
     "el calendario del equipo — ¿hablamos mañana para replanificar?", "es"),
]


def all_pairs():
    """Return [(raw, concise, tag)] for the whole eval set."""
    out = []
    for group, name in ((META, "meta_narration"), (REPETITION, "repetition"),
                        (BURIED, "buried_lede"), (MULTI, "multi_topic"),
                        (CORRECTION, "correction"), (RELAY, "relay"),
                        (ALREADY_TIGHT, "already_tight"),
                        (LONG, "long_ramble")):
        for raw, concise, lang in group:
            out.append((raw, concise, f"{name}_{lang}"))
    return out
