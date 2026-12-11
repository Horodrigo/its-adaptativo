"""Atividades de recuperação. Não copiam afirmações do rascunho nem executam a entrada."""
from __future__ import annotations

import re

from backend.tutor.relevance import terms
from backend.tutor.verification import assembly_side, index_hint, input_hint


def topic_for(question: str) -> str | None:
    words = set(terms(question))
    if words & {"finally", "try", "except", "open"}:
        return None
    # A operação solicitada tem precedência sobre o recipiente ou um nome citado.
    if words & {"formatacao", "formatar", "formatado", "formatada", "format", "formatting"} or re.search(
        r"\bf[- ]?strings?\b|:\.\d+f\b|\bcasas? decimais\b", question, re.I
    ):
        return "format"
    if any(w.startswith(("desempacot", "unpack")) for w in words):
        return "unpack"
    if words & {"tipo", "type", "tipagem", "types"} and words & {"variavel", "nome", "atribuicao", "reatribuicao", "name", "assignment"} and not words & {"input", "int", "float", "bool"}:
        return "binding"
    if words & {"pertencimento", "membership"} or (
        "in" in words and "for" not in words and words & {"string", "lista", "sequencia"}
        and re.search(r"\b(?:com|operador|operator|usando|usar|de|teste)\s+[`'\"]?in\b", question, re.I)
    ):
        return "membership"
    if assembly_side(question):
        return "assembly"
    if "count" in words or words & {"contagem", "ocorrencia"} and words & {"letra", "string", "caractere"}:
        return "count"
    if words & {"produto", "multiplicar", "multiplicacao"} and words & {
        "acumulador", "for", "lista", "fator", "inicial", "inicio", "inicializar"
    }:
        return "product"
    if "while" in words:
        if words & {"marcador", "sentinela", "sentinel", "ler", "leitura"}:
            return "sentinel"
        if words & {"tentativa", "and", "or", "ambas", "simultaneamente"}:
            return "conditions"
        return "while"
    if "for" in words and (words & {"laco", "loop", "iterar", "range", "in", "percorro", "percorrer"}
                           or re.search(r"\b(?:meu|um|no|o|do|com) for\b|\bfor loop\b", question, re.I)):
        if words & {"maior", "menor", "maximo", "minimo", "max", "min", "recorde"} and not words & {"quantas", "quanta", "contador", "contar"}:
            return "extreme"
        if words & {"contador", "contar", "quanta", "quanto", "quantidade"}:
            return "tally"
        if words & {"saldo", "acumulador", "soma", "subtotal", "total", "descontar", "subtrair"}:
            return "running"
        return "for"
    if re.search(r"(?:\*\*|//|[+\-*/%])=", question):
        return "updates"
    if "print" in words and words & {"sep", "end", "linha", "separador"}:
        return "print"
    if "input" in words:
        return "input"
    if "indice" in words and words & {"primeira", "primeiro", "ultimo", "ultima", "extremidade"}:
        return "ends"
    if ("identificador" in words or "nameerror" in question.casefold()
            or "variavel" in words and words & {"nome", "nomear"}):
        return "names"
    if ("atribuicao" in words and words & {"simultanea", "multipla"}) or {"troca", "variavel"} <= words:
        return "swap"
    if "replace" in words:
        return "replace"
    if words & {"slicing", "fatia", "fatiamento", "slice"}:
        return "slice"
    if words & {"potencia", "exponenciacao", "expoente"} or ("**" in question and "kwargs" not in words):
        return "power"
    if words & {"==", "!="}:
        return "equality"
    if words & {"and", "or"}:
        return "combine"
    if "bool" in words:
        return "truth"
    if "int" in words and words & {"truncar", "arredondar", "arredondamento", "float", "decimal"}:
        return "convert"
    if words & {"and", "or", "not", "booleano", "logico", "negacao"}:
        return "logic"
    if words & {"tipo", "type", "int", "float", "str", "bool", "conversao", "converter"}:
        return "type"
    if words & {"comparacao", "limite", "maior", "menor", "igual", "if", ">=", "<=", "==", "!="}:
        return "comparison"
    if words & {"string", "caractere", "texto", "concatenacao", "concatenar", "palavra"}:
        return "text"
    if words & {"expressao", "operacao", "operador", "divisao", "resto", "soma", "calculo"}:
        return "expression"
    return None


# Cada linha contém uma ação e uma pergunta. O exemplo é independente dos dados do aluno.
_TASKS = {
    "binding": {
        "neutral": "Anote cada atribuição em uma linha e consulte o tipo logo depois dela. Em qual linha a associação entre o nome e o valor pode mudar?",
        "guided": "Use o mesmo nome primeiro para 8 e depois para 'oito'. Que tipo você espera observar logo depois da segunda atribuição?",
        "standard": "Atribua ao mesmo nome 3, depois '3' e por fim 4. Que tipo você anotaria entre a segunda e a terceira atribuição?",
        "challenge": "Atribua ao mesmo nome 2, depois 2.0. Uma comparação dos valores basta para detectar a mudança de tipo e por quê?",
    },
    "format": {
        "neutral": "Separe em duas colunas o número guardado e o texto exibido. Qual valor você consultaria depois de formatar para verificar se o número mudou?",
        "guided": "Anote 2.476 e exiba esse número com uma casa decimal, sem reatribuir a variável. Que valor você prevê ao consultar a variável original?",
        "standard": "Guarde 7.126 e formate a exibição com duas casas decimais. Que valor você prevê na variável antes da próxima conta?",
        "challenge": "Compare 1.241 e 1.244 exibidos com duas casas decimais. Se os textos coincidirem, o que você prevê ao subtrair os números originais e por quê?",
    },
    "assembly": {
        "neutral": "Desenhe o conteúdo acumulado e coloque a próxima peça no lado indicado pelo enunciado. Que sequência aparece após o segundo passo?",
        "guided": "Comece com um cartão A e coloque o cartão B do lado indicado no exercício. Em que ordem você lê os cartões agora?",
        "standard": "Use três cartões diferentes, A, B e C. Seguindo a ordem de inserção pedida, como fica a sequência antes de inserir C?",
        "challenge": "Compare dois cartões iguais com dois cartões diferentes. Em qual teste inverter o lado de inserção muda o resultado e por quê?",
    },
    "unpack": {
        "neutral": "Numere separadamente os nomes de destino e os valores de origem. Como você conferiria o emparelhamento posição por posição?",
        "guided": "Escreva 8 e 3 numa linha e dois nomes em outra. Qual valor você ligaria ao primeiro nome no desempacotamento?",
        "standard": "Use três nomes e os valores 5, 7 e 9. Qual é a segunda associação que você registraria no papel antes de conferir no Python?",
        "challenge": "Tente o desempacotamento simples com dois nomes e três valores, sem asterisco. O que você prevê para essa diferença de quantidade e por quê?",
    },
    "membership": {
        "neutral": "Escreva a sequência em caixas, com um elemento por caixa. Qual unidade você compararia com o alvo de in em cada caso?",
        "guided": "Procure 'a' no texto 'ar' e na lista ['ar']. Que itens você compara com o alvo ao examinar a lista?",
        "standard": "Compare a busca de 'ab' no texto 'abc' e na lista ['abc']. Qual é o primeiro elemento inteiro da lista a comparar com o alvo?",
        "challenge": "Experimente procurar o texto vazio em uma string e em uma lista vazia. Que diferença você prevê e por quê?",
    },
    "running": {
        "neutral": "Registre o acumulador antes e depois de cada atualização. Que valor deve entrar no segundo passo para preservar o efeito do primeiro?",
        "guided": "Comece com 10 e desconte 2, depois 3. Que saldo deve estar disponível logo antes do segundo desconto?",
        "standard": "Parta de 7 e processe dois valores diferentes, 2 e 4, com a operação do exercício. Qual é o estado guardado antes de usar o 4?",
        "challenge": "Faça duas passagens, uma com mudança no saldo e outra sem mudança. Qual delas permite detectar uma reinicialização indevida e por quê?",
    },
    "combine": {
        "neutral": "Crie uma linha em que apenas um dos testes seja verdadeiro. Que decisão a regra do exercício exige nessa linha?",
        "guided": "Escreva True e False em colunas separadas. Que previsão você faria ao combinar esse mesmo par com cada operador lógico em estudo?",
        "standard": "Marque um primeiro teste verdadeiro e um segundo falso. Que resultado intermediário você prevê para essa combinação antes da decisão final?",
        "challenge": "Compare uma situação em que só o primeiro teste é verdadeiro com outra em que ambos são falsos. Qual distingue melhor and de or e por quê?",
    },
    "print": {
        "neutral": "Desenhe a saída de cada chamada em uma grade. Onde fica o cursor logo antes da próxima impressão?",
        "guided": "Imagine duas impressões, primeiro X e depois Y. Em que posição começaria o Y se a primeira impressão terminasse com um ponto?",
        "standard": "Teste duas chamadas curtas e varie só o final da primeira. Onde está o cursor assim que a primeira chamada termina?",
        "challenge": "Compare duas chamadas separadas com uma única chamada que recebe dois valores. Mudar apenas o separador afeta os dois testes da mesma forma e por quê?",
    },
    "convert": {
        "neutral": "Marque o decimal na reta entre dois inteiros. Como você compararia remover a parte fracionária com escolher o vizinho mais próximo?",
        "guided": "Marque 2,7 entre 2 e 3. Qual inteiro você preveria se apagasse a parte fracionária antes de testar int?",
        "standard": "Marque −1,7 na reta. Qual vizinho você anotaria como previsão antes de comparar int com round?",
        "challenge": "Teste int e round com 2.9 e −2.9. Que regra explica as diferenças dos dois lados de zero e por quê?",
    },
    "power": {
        "neutral": "Separe o fator inicial da potência e escreva uma linha por repetição. Qual fator volta a aparecer em cada linha?",
        "guided": "Imagine 3 cartões e triplique a quantidade duas vezes. Quantos cartões você registra depois da primeira etapa?",
        "standard": "Parta de 4 e multiplique por 3 em duas etapas. Que valor você anota antes da segunda multiplicação?",
        "challenge": "Compare os expoentes zero e um para a mesma base positiva. Qual caso representa nenhuma etapa de crescimento e por quê?",
    },
    "truth": {
        "neutral": "Faça uma tabela com tipo, conteúdo e previsão para bool. Qual entrada permite isolar o efeito de ter algum caractere?",
        "guided": "Ponha um espaço entre aspas e compare com duas aspas sem nada dentro. Qual comprimento você anotaria para cada texto antes de testar bool?",
        "standard": "Separe '00', '' e 0 por tipo. Que comprimentos você registraria apenas para os textos antes de comparar os valores lógicos?",
        "challenge": "Teste bool com uma string vazia e outra contendo apenas um espaço. As previsões coincidem e por quê?",
    },
    "equality": {
        "neutral": "Escreva um par de valores iguais e outro de valores diferentes. Que decisão a regra do exercício exige para cada par antes de testar o operador?",
        "guided": "Considere duas luzes apagadas e depois acenda só uma. Que decisão você esperaria da regra no segundo caso?",
        "standard": "Use os pares (True, True) e (True, False). Que resultado você anota para a segunda comparação antes de decidir a ação?",
        "challenge": "Compare os pares (True, False) e (False, True). Inverter as entradas muda o resultado do teste e por quê?",
    },
    "slice": {
        "neutral": "Numere os caracteres e marque as duas fronteiras da fatia. Como uma fatia curta ajudaria a testar a fronteira da direita?",
        "guided": "Escreva LAGO com uma posição por letra. Ao testar uma fatia com limites 1 e 2, qual letra você prevê que entrará primeiro?",
        "standard": "Desenhe os índices de CASA. Qual comprimento você prevê para a fatia de 0 até o limite 2 antes de olhar o texto retornado?",
        "challenge": "Use a palavra RIO e coloque os dois limites da fatia na posição 1. O que você prevê para o comprimento e por quê?",
    },
    "replace": {
        "neutral": "Registre o texto original e guarde o retorno de replace em outro nome. Quais dois valores você compararia após a chamada?",
        "guided": "Anote 'casa' e teste a troca de 'a' por 'o' guardando o retorno à parte. O que você espera ler no nome original?",
        "standard": "Use 'ovo' e guarde o retorno da troca de 'o' por 'a' separadamente. Que valor você prevê no nome inicial antes de qualquer reatribuição?",
        "challenge": "Compare uma troca de letra presente com outra de letra ausente. Qual experimento permite distinguir retorno de alteração no próprio texto e por quê?",
    },
    "sentinel": {
        "neutral": "Use colunas para leitura, teste de parada e processamento. Em qual coluna o marcador deve aparecer pela última vez?",
        "guided": "Simule uma fila com 'X' e depois um marcador de parada. Ao ler o segundo item, qual teste você faria antes de processá-lo?",
        "standard": "Trace a fila 'R', 'S', 'PARAR' com o último item como marcador. Que itens já devem estar processados no instante da última leitura?",
        "challenge": "Ponha o marcador na primeira posição da fila. Quantos dados devem ser processados e por quê?",
    },
    "conditions": {
        "neutral": "Anote separadamente cada condição antes do teste e depois da atualização. Qual delas pode mudar na última passagem?",
        "guided": "Escreva dois testes, um sobre um saldo de 1 e outro sobre uma escolha. Se o saldo cair para zero, qual teste você reavalia primeiro?",
        "standard": "Trace dois testes booleanos, um verdadeiro e um falso. Que resultado intermediário o operador que os une produz antes de decidir se o laço continua?",
        "challenge": "Faça duas causas de parada ocorrerem na mesma passagem. Como você distinguiria o motivo do encerramento do resultado da tarefa e por quê?",
    },
    "tally": {
        "neutral": "Separe em colunas o item, o teste e a mudança no contador. Quanto o contador deve mudar quando um único item passa no teste?",
        "guided": "Use dois itens de valores 6 e 7 e suponha que só o primeiro seja aceito. Que contagem parcial você espera após o primeiro item?",
        "standard": "Considere [3, 8, 4] e conte apenas os valores pares. Que contagem parcial você espera logo após visitar o 8?",
        "challenge": "Compare duas listas com um único item aceito, uma com 6 e outra com 8. Qual resultado deveria permanecer igual ao contar e por quê?",
    },
    "extreme": {
        "neutral": "Trace o candidato inicial e o primeiro item da lista lado a lado. Como você verificaria se o candidato final é uma das medições?",
        "guided": "Use uma lista com uma única medição de −6. Que resultado seria aceitável como extremo dessa lista?",
        "standard": "Compare sua escolha inicial com o primeiro valor de [−8, −3]. Que candidato fica guardado antes da segunda comparação?",
        "challenge": "Teste uma lista só de valores negativos e outra só de positivos. Quando um candidato fixo de fora da lista pode vencer todas as comparações e por quê?",
    },
    "type": {
        "neutral": "Anote o valor e o tipo em colunas separadas. Que tipo você prevê imediatamente antes da operação?",
        "guided": "Ponha 8 e '8' lado a lado. Como você verificaria o tipo de cada um com type?",
        "standard": "Compare 3 e 3.0 antes de usá-los em um cálculo. Que tipo você registraria para cada operando?",
        "challenge": "Compare '0', 0 e 0.0 com type. Que diferenças você espera apesar da semelhança visual e por quê?",
    },
    "count": {
        "neutral": "Marque cada trecho que coincide exatamente com o alvo. Quais marcas você conferiria com count?",
        "guided": "Escreva 'BbB' em três cartões e use 'b' como alvo. O primeiro cartão coincide exatamente com o alvo?",
        "standard": "Percorra 'TtTt' procurando 't'. Que contagem parcial você anotaria após os dois primeiros caracteres?",
        "challenge": "Compare a busca de 'r' em 'RR' antes e depois de converter o texto para minúsculas. O que muda e por quê?",
    },
    "product": {
        "neutral": "Faça um teste com um único fator diferente de zero. Que valor inicial deixaria esse fator intacto após a multiplicação?",
        "guided": "Use apenas o fator 5 e deixe uma caixa vazia para o valor inicial. O que deveria entrar na caixa para o produto continuar valendo 5?",
        "standard": "Simule dois fatores, 7 e 3, com um valor inicial a escolher. Que resultado parcial você precisa obter antes de processar o 3?",
        "challenge": "Teste o mesmo valor inicial com duas listas de um único fator, [0] e [-4]. Qual delas distingue melhor as escolhas de início e por quê?",
    },
    "updates": {
        "neutral": "Desenhe uma linha por atualização, na ordem escrita. Qual valor sai da primeira linha para entrar na seguinte?",
        "guided": "Comece com 5 pontos, some 2 e depois dobre o saldo. Que valor entra na etapa de dobrar?",
        "standard": "Parta de 6, triplique e depois desconte 2. Que valor fica guardado imediatamente antes do desconto?",
        "challenge": "Parta de zero e compare duas ordens para somar 2 e dobrar. O que muda ao inverter as operações e por quê?",
    },
    "names": {
        "neutral": "Alinhe o nome escrito na definição e o da leitura. Que diferença de grafia ou de símbolo você verificaria primeiro nas regras de nomes?",
        "guided": "Escreva 'nota2' e 'Nota2' um abaixo do outro. Qual é a primeira posição em que as grafias diferem?",
        "standard": "Compare 'fila2' e '2fila' com as regras de identificadores. Que regra você aplicaria ao primeiro caractere de cada nome?",
        "challenge": "Compare 'total', 'Total' e 'total_' como nomes de variáveis. Quais poderiam coexistir sem se substituir e por quê?",
    },
    "swap": {
        "neutral": "Separe em duas colunas os dados de origem e os destinos. Quais valores estão à direita antes de qualquer mudança?",
        "guided": "Ponha 2 e 7 em dois cartões separados. Que cartão você copiaria primeiro para registrar o lado direito de uma troca?",
        "standard": "Imagine uma troca de 3 e 8. Em qual ordem os valores aparecem à direita antes de escrever nos destinos?",
        "challenge": "Simule uma troca com dois valores iguais e outra com valores distintos. Qual teste revelaria uma sobrescrita indevida e por quê?",
    },
    "while": {
        "neutral": "Faça uma linha para cada teste do while, com o estado e o resultado da condição. Qual é a primeira linha em que o corpo deve ser pulado?",
        "guided": "Imagine um contador em 2 que cresce de um em um enquanto for menor que 4. Que valor será testado logo após o primeiro incremento?",
        "standard": "Parta de 3 e avance de 2 em 2 enquanto o valor for menor que 8. Qual valor será comparado no segundo teste?",
        "challenge": "Escolha um estado inicial que já torne falsa a condição do seu while. O que acontece com o corpo nesse caso e por quê?",
    },
    "for": {
        "neutral": "Monte uma linha por passagem do for e separe a posição do valor visitado. Que dado da primeira linha entra na operação do laço?",
        "guided": "Use a lista [6, 9] e aponte para o primeiro item. Qual valor o for entrega nessa passagem ao percorrer os itens diretamente?",
        "standard": "Percorra os valores de [4, 8, 5] na ordem. Que valor está na variável do for na segunda passagem, antes de executar o corpo?",
        "challenge": "Refaça o rastreamento do for com uma lista vazia. Que etapas do seu procedimento ainda acontecem e por quê?",
    },
    "logic": {
        "neutral": "Separe o valor de cada variável do resultado da expressão lógica. Que valores você registraria antes da avaliação?",
        "guided": "Comece com um sinal que vale False e escreva esse valor numa coluna de entrada. Que resultado você registraria ao negar o sinal em outra coluna?",
        "standard": "Tome dois sinais, True e False. Que valor intermediário você obtém ao negar apenas o segundo antes de combinar os dois?",
        "challenge": "Compare avaliar uma negação com guardar seu resultado na mesma variável, inicialmente True. O que muda na próxima leitura e por quê?",
    },
    "comparison": {
        "neutral": "Marque na reta os valores que separam os casos. Qual comparação você testaria exatamente na fronteira?",
        "guided": "Considere o teste de ser menor que 5 e marque 4, 5 e 6. Qual resultado você prevê para o valor do meio?",
        "standard": "Considere um limite de 10 e o valor 10. Que resultado parcial você anotaria para a comparação estrita antes de decidir o caminho?",
        "challenge": "Use um valor exatamente igual ao limite e compare o teste estrito com o que admite igualdade. Qual decisão muda e por quê?",
    },
    "text": {
        "neutral": "Escreva o texto entre delimitadores e marque cada caractere, inclusive os espaços. Que trecho você examinaria antes e depois da operação?",
        "guided": "Escreva 'A B' em uma fileira, com uma casa por caractere. O que vai na segunda casa?",
        "standard": "Use 'Lua ' com um espaço final e anote o comprimento antes da operação. Que caracteres entram nessa medida inicial?",
        "challenge": "Repita a operação com um texto vazio e com um único espaço. Em qual etapa os dois casos se distinguem e por quê?",
    },
    "expression": {
        "neutral": "Separe a expressão em operações menores. Qual delas você avaliaria primeiro e com quais valores?",
        "guided": "Escreva 2 mais o dobro de 3 e sublinhe a multiplicação. Qual valor você levaria dessa parte para a soma?",
        "standard": "Considere 4 somado ao produto de 2 por 5. Qual resultado parcial você anotaria antes da soma?",
        "challenge": "Teste a expressão com um operando igual a zero. Qual etapa exige atenção especial e por quê?",
    },
}


def activity(topic: str | None, level: str, language: str) -> str | None:
    if topic == "input":
        return input_hint(level, language)
    if topic == "ends":
        return index_hint(level, language)
    if topic not in _TASKS:
        return None
    if language == "en":
        # As perguntas não podem depender de uma tradução automática do rascunho retido.
        targets = {
            "binding": "the value and type immediately after each assignment to the same name",
            "format": "the stored number and its formatted representation separately",
            "assembly": "the second insertion on the side specified in the question",
            "unpack": "the positions of the input values and destination names",
            "membership": "the unit that in compares with the target in each sequence",
            "running": "the accumulator just before and after the second update",
            "combine": "two conditions when only one of them holds",
            "print": "the cursor position after each print", "convert": "the two integers next to a negative decimal",
            "power": "the starting value and each repeated factor", "truth": "the type and contents before applying bool",
            "equality": "one pair of equal values and one unequal pair", "slice": "both boundaries on a numbered word",
            "replace": "the original string and the separate return value", "sentinel": "each read, test and processing step",
            "conditions": "each Boolean test independently", "tally": "the change in the counter for each accepted item",
            "extreme": "the candidate before and after each comparison",
            "type": "the value and its type before the operation",
            "count": "each exact match in a short string", "product": "the running product for a single nonzero factor",
            "updates": "the value before and after each update", "names": "the spelling of each identifier",
            "swap": "the right-hand values before assignment", "while": "the condition before the loop body",
            "for": "the item and its position at each iteration", "logic": "the inputs and the Boolean result",
            "comparison": "the comparison at the boundary", "text": "each character, including spaces",
            "expression": "the operands of the first operation",
        }
        questions = {
            "neutral": "Which step would you check first?",
            "guided": "Start with one item or value. What do you predict for the first step?",
            "standard": "What intermediate state would you record just before the next step?",
            "challenge": "If you change just one input at the boundary, what changes and why?",
        }
        return f"Trace {targets[topic]}. {questions[level]}"
    return _TASKS[topic][level]
