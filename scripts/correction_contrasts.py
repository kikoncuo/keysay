"""Hand-authored contrast pairs for correction cues that are also ordinary words.

The trained model handles "no perdón" and "no wait" correctly but fails on
"no espera", keeping the retracted value and rendering the cue as content:

    el vuelo sale a las seis y cuarto no espera a las siete y cuarto
    -> "El vuelo sale a las 6:15, así que no esperamos a las 7:15."   WRONG

The problem is not correction handling in general — it is that `espera` is both
a retraction cue and the verb "wait". Generated data does not reliably supply
both senses, because the generator has to be asked for each one separately and
defaults to whichever reading it finds more natural.

This is the same fix that worked for the corrector's `oye`: the model learned it
only once the corpus contained the word deleted 130 times AND kept 54 times.
A word's two roles are learned from contrast, not from volume in one role.

Each ambiguous word below appears in both roles, deliberately paired:
  CUE  — a retraction. Strip it, keep the corrected value, drop the retracted one.
  WORD — ordinary vocabulary. Keep it; there is nothing to correct.

Entries are (raw, concise, role) where role is "cue" or "word".
"""

# --- espera / esperar: the failing case -------------------------------------
ESPERA = [
    ("el vuelo sale a las seis y cuarto no espera a las siete y cuarto así que salimos de casa a las cinco",
     "El vuelo sale a las 7:15, salimos de casa a las 5.", "cue"),
    ("la reunión es el martes espera no el miércoles a las diez",
     "La reunión es el miércoles a las 10.", "cue"),
    ("ponme tres cafés espera cuatro que viene también Marta",
     "Ponme 4 cafés, que viene también Marta.", "cue"),
    ("te llamo a las ocho no espera a las nueve que salgo tarde del trabajo",
     "Te llamo a las 9, que salgo tarde del trabajo.", "cue"),
    ("la cita es en la clínica del centro espera no en la de la calle Goya",
     "La cita es en la clínica de la calle Goya.", "cue"),
    ("reserva para seis personas espera perdón para ocho",
     "Reserva para 8 personas.", "cue"),
    ("el pedido llega el jueves no espera el viernes por la mañana",
     "El pedido llega el viernes por la mañana.", "cue"),
    ("son cuarenta euros espera no cincuenta con el envío incluido",
     "Son 50 euros con el envío incluido.", "cue"),
    # espera as a real imperative — must survive
    ("oye espera un momento antes de enviar el correo que quiero revisarlo",
     "Espera un momento antes de enviar el correo, quiero revisarlo.", "word"),
    ("dile a Marcos que espera en la puerta que llego en cinco minutos",
     "Dile a Marcos que espere en la puerta, llego en 5 minutos.", "word"),
    ("espera a que confirmen la reserva antes de comprar los billetes",
     "Espera a que confirmen la reserva antes de comprar los billetes.", "word"),
    ("no espera nadie en la sala todavía puedes entrar cuando quieras",
     "No espera nadie en la sala todavía, puedes entrar cuando quieras.", "word"),
    ("la lista de espera es de tres meses para esa consulta",
     "La lista de espera es de 3 meses para esa consulta.", "word"),
    ("pues espera sentado porque no van a contestar hoy",
     "Espera sentado, no van a contestar hoy.", "word"),
    ("me dijo que espera tu respuesta antes del viernes",
     "Me dijo que espera tu respuesta antes del viernes.", "word"),
    ("hay mucha espera en urgencias esta tarde mejor vamos mañana",
     "Hay mucha espera en urgencias esta tarde, mejor vamos mañana.", "word"),
]

# --- wait -------------------------------------------------------------------
WAIT = [
    ("book the room for tuesday wait no wednesday at ten",
     "Book the room for Wednesday at 10.", "cue"),
    ("we need fifteen chairs wait twenty because the other team is joining",
     "We need 20 chairs, the other team is joining.", "cue"),
    ("send it to Priya wait no send it to Marcus he is covering this week",
     "Send it to Marcus, he's covering this week.", "cue"),
    ("the deploy is at midnight wait actually at two because of the maintenance window",
     "The deploy is at 2, because of the maintenance window.", "cue"),
    ("I'll be there at six wait make it seven traffic is bad",
     "I'll be there at 7, traffic is bad.", "cue"),
    # wait as verb or noun — must survive
    ("tell Maya to wait for the health check to pass before deploying",
     "Tell Maya to wait for the health check to pass before deploying.", "word"),
    ("the wait at the clinic was over an hour this morning",
     "The wait at the clinic was over an hour this morning.", "word"),
    ("can you wait outside the meeting room until they finish",
     "Can you wait outside the meeting room until they finish?", "word"),
    ("we can't wait until friday the client needs it tomorrow",
     "We can't wait until Friday, the client needs it tomorrow.", "word"),
    ("there is a three week wait for that appointment",
     "There's a 3-week wait for that appointment.", "word"),
]

# --- mejor: cue vs comparative adjective ------------------------------------
MEJOR = [
    ("quedamos el jueves no mejor el viernes que tengo menos lío",
     "Quedamos el viernes, tengo menos lío.", "cue"),
    ("mándalo por correo mejor por WhatsApp que lo veo antes",
     "Mándalo por WhatsApp, que lo veo antes.", "cue"),
    ("pide diez unidades no mejor quince que se acaban rápido",
     "Pide 15 unidades, que se acaban rápido.", "cue"),
    # mejor as adjective / adverb
    ("este método es mejor para los archivos grandes que el anterior",
     "Este método es mejor para los archivos grandes que el anterior.", "word"),
    ("dile a Ana que el informe está mucho mejor que la primera versión",
     "Dile a Ana que el informe está mucho mejor que la primera versión.", "word"),
    ("es mejor que llames tú porque a mí no me contestan",
     "Es mejor que llames tú, a mí no me contestan.", "word"),
    ("cuanto antes mejor porque cierran a las seis",
     "Cuanto antes mejor, cierran a las 6.", "word"),
]

# --- perdón / perdona: cue vs genuine apology -------------------------------
PERDON = [
    ("necesito cinco cajas no perdón ocho cajas de guantes",
     "Necesito 8 cajas de guantes.", "cue"),
    ("la factura es la doscientos cuatro perdón la doscientos cuarenta",
     "La factura es la 240.", "cue"),
    # a real apology — content, not a cue
    ("dile a Laura perdón por lo de ayer que se me fue la cabeza",
     "Dile a Laura perdón por lo de ayer, se me fue la cabeza.", "word"),
    ("perdona que te escriba tan tarde pero es urgente lo del contrato",
     "Perdona que te escriba tan tarde, pero lo del contrato es urgente.", "word"),
    ("le pedí perdón por llegar tarde a la cena de ayer",
     "Le pedí perdón por llegar tarde a la cena de ayer.", "word"),
]

# --- actually: cue vs genuine adverb ----------------------------------------
ACTUALLY = [
    ("let's meet at three actually make it four I have a call before",
     "Let's meet at 4, I have a call before.", "cue"),
    ("send the draft to Ben actually to Priya she is reviewing this sprint",
     "Send the draft to Priya, she's reviewing this sprint.", "cue"),
    # genuine contrastive adverb
    ("the numbers were actually better than we forecast for the quarter",
     "The numbers were actually better than we forecast for the quarter.", "word"),
    ("I actually prefer the older interface it was faster to navigate",
     "I actually prefer the older interface, it was faster to navigate.", "word"),
    ("tell Sam that the migration actually finished ahead of schedule",
     "Tell Sam the migration actually finished ahead of schedule.", "word"),
]

# --- digo: cue vs the verb "I say" ------------------------------------------
DIGO = [
    ("llego a las siete digo a las ocho que salgo tarde",
     "Llego a las 8, que salgo tarde.", "cue"),
    ("son tres semanas digo cuatro de plazo para la entrega",
     "Son 4 semanas de plazo para la entrega.", "cue"),
    ("siempre digo lo mismo en estas reuniones y nunca me hacen caso",
     "Siempre digo lo mismo en estas reuniones y nunca me hacen caso.", "word"),
    ("cuando digo mañana me refiero al martes no al lunes",
     "Cuando digo mañana me refiero al martes, no al lunes.", "word"),
]

# --- corrections embedded in other shapes -----------------------------------
# Real dictation mixes a correction into a relay or a multi-part message. The
# generated corpus keeps corrections almost entirely inside their own category,
# so these combinations are otherwise unrepresented.
EMBEDDED = [
    ("oye dile a Carmen que la reunión es el lunes no espera el martes a las diez en la sala B",
     "Dile a Carmen que la reunión es el martes a las 10 en la sala B.", "cue"),
    ("pregúntale a Javier si puede traer cuatro sillas no seis para la presentación",
     "Pregúntale a Javier si puede traer 6 sillas para la presentación.", "cue"),
    ("tell Marcus the build is on version twelve wait thirteen and ask him not to deploy yet",
     "Tell Marcus the build is on version 13 and ask him not to deploy yet.", "cue"),
    ("dos cosas dile a Ana que llegamos a las ocho no a las nueve y que traiga el proyector",
     "Dos cosas: dile a Ana que llegamos a las 9 y que traiga el proyector.", "cue"),
    ("quería decirle a Sofía que el presupuesto es de treinta mil no perdón cuarenta mil "
     "y que lo revise antes del viernes",
     "Sofía, el presupuesto es de 40.000 y revísalo antes del viernes.", "cue"),
    ("necesito que llames al fisio y le digas que la cita del martes espera del miércoles "
     "la tengo que mover otra vez",
     "Llama al fisio y dile que tengo que mover la cita del miércoles otra vez.", "cue"),
]


def all_pairs():
    """Return [(raw, concise, tag)] across every ambiguous cue."""
    out = []
    for group, name in ((ESPERA, "espera"), (WAIT, "wait"), (MEJOR, "mejor"),
                        (PERDON, "perdon"), (ACTUALLY, "actually"), (DIGO, "digo"),
                        (EMBEDDED, "embedded")):
        for raw, concise, role in group:
            out.append((raw, concise, f"{name}_{role}"))
    return out
