# Programação Orientada a Objetos (POO) em Python

## 1. Conceitos Fundamentais de POO

Programação Orientada a Objetos é um paradigma que organiza o código em torno de **objetos**, que combinam dados (atributos) e comportamentos (métodos).

### 1.1 Por que POO?

- **Modularidade**: código organizado em unidades lógicas
- **Reutilização**: classes podem ser usadas múltiplas vezes
- **Manutenibilidade**: mudanças localizadas e controladas
- **Escalabilidade**: projetos grandes ficam mais gerenciáveis

### 1.2 Conceitos Principais

- **Classe**: modelo/template para criar objetos
- **Objeto (instância)**: cópia concreta de uma classe
- **Atributo**: dado associado a um objeto
- **Método**: função que pertence a um objeto
- **Herança**: uma classe herda características de outra
- **Encapsulamento**: proteção de dados internos
- **Polimorfismo**: objetos de tipos diferentes respondendo ao mesmo método

---

## 2. Definindo Classes

### 2.1 Sua Primeira Classe

```python
class Pessoa:
    """Representa uma pessoa com nome e idade"""
    
    # Atributo de classe (compartilhado por todas as instâncias)
    especie = "Homo sapiens"
    
    # Método inicializador (construtor)
    def __init__(self, nome, idade):
        # Atributos de instância (específicos de cada objeto)
        self.nome = nome
        self.idade = idade
    
    # Método
    def saudacao(self):
        return f"Olá, meu nome é {self.nome}"
    
    def fazer_aniversario(self):
        self.idade += 1
        return f"{self.nome} agora tem {self.idade} anos"

# Criar instâncias
pessoa1 = Pessoa("Alice", 28)
pessoa2 = Pessoa("Bob", 35)

# Acessar atributos
print(pessoa1.nome)      # Alice
print(pessoa1.idade)     # 28
print(pessoa2.idade)     # 35

# Chamar métodos
print(pessoa1.saudacao())           # Olá, meu nome é Alice
print(pessoa1.fazer_aniversario())  # Alice agora tem 29 anos

# Atributo de classe
print(pessoa1.especie)  # Homo sapiens
print(Pessoa.especie)   # Homo sapiens
```

### 2.2 Método __init__ (Construtor)

O `__init__` é chamado automaticamente quando um objeto é criado.

```python
class Livro:
    def __init__(self, titulo, autor, paginas):
        self.titulo = titulo
        self.autor = autor
        self.paginas = paginas
        self.pagina_atual = 1
    
    def abrir(self):
        return f"Abrindo '{self.titulo}'..."
    
    def ler(self, paginas):
        self.pagina_atual += paginas
        return f"Você leu {paginas} páginas. Está na página {self.pagina_atual}"

livro = Livro("1984", "George Orwell", 328)
print(livro.abrir())   # Abrindo '1984'...
print(livro.ler(50))   # Você leu 50 páginas. Está na página 51
```

### 2.3 Método __str__ e __repr__

Controlam como o objeto é representado como string.

```python
class Carro:
    def __init__(self, marca, modelo, ano):
        self.marca = marca
        self.modelo = modelo
        self.ano = ano
    
    def __str__(self):
        """Retorna uma representação legível para humanos"""
        return f"{self.ano} {self.marca} {self.modelo}"
    
    def __repr__(self):
        """Retorna uma representação técnica"""
        return f"Carro('{self.marca}', '{self.modelo}', {self.ano})"

carro = Carro("Toyota", "Corolla", 2023)
print(str(carro))   # 2023 Toyota Corolla
print(repr(carro))  # Carro('Toyota', 'Corolla', 2023)
print(carro)        # 2023 Toyota Corolla (usa __str__)
```

---

## 3. Atributos e Métodos

### 3.1 Atributos de Instância vs Classe

```python
class Contador:
    contador_global = 0  # Atributo de classe
    
    def __init__(self, nome):
        self.nome = nome  # Atributo de instância
        Contador.contador_global += 1
    
    def mostrar_contagem(self):
        return f"Total de instâncias: {Contador.contador_global}"

c1 = Contador("A")
c2 = Contador("B")
c3 = Contador("C")

print(c1.mostrar_contagem())      # Total de instâncias: 3
print(Contador.contador_global)   # 3
```

### 3.2 Métodos de Instância vs Classe vs Estáticos

```python
class Matematica:
    pi = 3.14159  # Atributo de classe
    
    def __init__(self, valor):
        self.valor = valor  # Atributo de instância
    
    # Método de instância (recebe self)
    def dobrar(self):
        return self.valor * 2
    
    # Método de classe (recebe cls)
    @classmethod
    def criar_do_texto(cls, texto_valor):
        """Factory method: cria instância a partir de texto"""
        return cls(float(texto_valor))
    
    # Método estático (não recebe self nem cls)
    @staticmethod
    def eh_par(numero):
        return numero % 2 == 0

# Métodos de instância
m = Matematica(5)
print(m.dobrar())  # 10

# Método de classe
m2 = Matematica.criar_do_texto("3.5")
print(m2.valor)  # 3.5

# Método estático
print(Matematica.eh_par(4))  # True
print(Matematica.eh_par(5))  # False
```

### 3.3 Propriedades (@property)

Transformam um método em um atributo acessível.

```python
class Temperatura:
    def __init__(self, celsius):
        self._celsius = celsius  # Convenção: _ indica privado
    
    @property
    def celsius(self):
        """Getter: acesso de leitura"""
        return self._celsius
    
    @property
    def fahrenheit(self):
        """Calcula Fahrenheit sob demanda"""
        return (self._celsius * 9/5) + 32
    
    @celsius.setter
    def celsius(self, valor):
        """Setter: acesso de escrita"""
        if valor < -273.15:
            raise ValueError("Temperatura abaixo do zero absoluto")
        self._celsius = valor

temp = Temperatura(0)
print(temp.celsius)     # 0 (uso como atributo, mas é método)
print(temp.fahrenheit)  # 32.0

temp.celsius = 25
print(temp.fahrenheit)  # 77.0

# temp.celsius = -300  # Lança ValueError
```

---

## 4. Herança

### 4.1 Herança Simples

```python
class Animal:
    def __init__(self, nome):
        self.nome = nome
    
    def fazer_som(self):
        return f"{self.nome} faz um som"

class Cachorro(Animal):  # Herda de Animal
    def fazer_som(self):  # Override (sobrescrita)
        return f"{self.nome} faz: Au au!"

class Gato(Animal):
    def fazer_som(self):
        return f"{self.nome} faz: Miau!"

# Usar a herança
cachorro = Cachorro("Rex")
gato = Gato("Miau")

print(cachorro.fazer_som())  # Rex faz: Au au!
print(gato.fazer_som())      # Miau faz: Miau!
```

### 4.2 Chamando Método da Classe Pai (super)

```python
class Veiculo:
    def __init__(self, marca, modelo):
        self.marca = marca
        self.modelo = modelo
    
    def descrever(self):
        return f"Veículo: {self.marca} {self.modelo}"

class Carro(Veiculo):
    def __init__(self, marca, modelo, numero_portas):
        super().__init__(marca, modelo)  # Chama __init__ da classe pai
        self.numero_portas = numero_portas
    
    def descrever(self):
        descricao_pai = super().descrever()  # Chama método da classe pai
        return f"{descricao_pai} com {self.numero_portas} portas"

carro = Carro("Honda", "Civic", 4)
print(carro.descrever())  # Veículo: Honda Civic com 4 portas
```

### 4.3 Verificar Tipo (isinstance, issubclass)

```python
class Forma:
    pass

class Circulo(Forma):
    pass

class Quadrado(Forma):
    pass

circulo = Circulo()
quadrado = Quadrado()

# isinstance: verifica se objeto é instância de uma classe
print(isinstance(circulo, Circulo))   # True
print(isinstance(circulo, Forma))     # True (é subclasse)
print(isinstance(circulo, Quadrado))  # False

# issubclass: verifica se classe é subclasse de outra
print(issubclass(Circulo, Forma))     # True
print(issubclass(Quadrado, Forma))    # True
print(issubclass(Forma, Circulo))     # False
```

### 4.4 Herança Múltipla

```python
class Terrestre:
    def andar(self):
        return "Andando na terra"

class Aquatico:
    def nadar(self):
        return "Nadando na água"

class Pato(Terrestre, Aquatico):  # Herda de ambas
    pass

pato = Pato()
print(pato.andar())   # Andando na terra
print(pato.nadar())   # Nadando na água
```

---

## 5. Encapsulamento

Controlar o acesso aos atributos de um objeto.

### 5.1 Atributos Privados e Protegidos

```python
class ContaBancaria:
    def __init__(self, titular, saldo_inicial):
        self.titular = titular
        self._saldo = saldo_inicial      # Protegido (convenção)
        self.__numero_conta = "12345"    # Privado (nome mangling)
    
    def depositar(self, valor):
        """Interface pública para modificar _saldo"""
        if valor > 0:
            self._saldo += valor
            print(f"Depósito de R$ {valor} realizado")
        else:
            print("Valor deve ser positivo")
    
    def sacar(self, valor):
        """Interface pública para modificar _saldo"""
        if 0 < valor <= self._saldo:
            self._saldo -= valor
            print(f"Saque de R$ {valor} realizado")
        else:
            print("Saldo insuficiente")
    
    def obter_saldo(self):
        """Getter para leitura de _saldo"""
        return self._saldo

# Uso
conta = ContaBancaria("João", 1000)
print(conta.obter_saldo())  # 1000

conta.depositar(500)        # Depósito de R$ 500 realizado
print(conta.obter_saldo())  # 1500

conta.sacar(200)            # Saque de R$ 200 realizado
print(conta.obter_saldo())  # 1300

# Acesso direto é possível (Python não força):
conta._saldo = -1000  # Possível, mas não recomendado
# conta.__numero_conta  # Lança AttributeError (privado)
```

### 5.2 Atributos Privados com Name Mangling

```python
class Pessoa:
    def __init__(self, nome, cpf):
        self.nome = nome
        self.__cpf = cpf  # Private attribute
    
    def obter_cpf_parcial(self):
        """Retorna CPF parcialmente mascarado"""
        return f"***{self.__cpf[-4:]}"

pessoa = Pessoa("Alice", "12345678900")
print(pessoa.obter_cpf_parcial())  # ***8900
print(pessoa.__cpf)                # ❌ AttributeError

# Python faz name mangling internamente:
print(pessoa._Pessoa__cpf)  # 12345678900 (não recomendado acessar assim)
```

---

## 6. Polimorfismo

### 6.1 Duck Typing

"Se parece com um pato, nada como um pato e grasna como um pato, então é um pato"

```python
class Passaro:
    def fazer_som(self):
        return "Som de pássaro"

class Cachorro:
    def fazer_som(self):
        return "Au au!"

class Pessoa:
    def fazer_som(self):
        return "Olá!"

def fazer_barulho(animal):
    """Funciona com qualquer objeto que tenha fazer_som()"""
    print(animal.fazer_som())

passaro = Passaro()
cachorro = Cachorro()
pessoa = Pessoa()

fazer_barulho(passaro)   # Som de pássaro
fazer_barulho(cachorro)  # Au au!
fazer_barulho(pessoa)    # Olá!
```

### 6.2 Polimorfismo com Herança

```python
from abc import ABC, abstractmethod

class Funcionario(ABC):  # Classe abstrata
    def __init__(self, nome, salario):
        self.nome = nome
        self.salario = salario
    
    @abstractmethod
    def calcular_bonus(self):
        """Subclasses devem implementar este método"""
        pass

class Gerente(Funcionario):
    def calcular_bonus(self):
        return self.salario * 0.20  # 20% de bônus

class Desenvolvedor(Funcionario):
    def calcular_bonus(self):
        return self.salario * 0.15  # 15% de bônus

class Vendedor(Funcionario):
    def calcular_bonus(self):
        return self.salario * 0.10  # 10% de bônus

# Usar polimorfismo
funcionarios = [
    Gerente("Carlos", 5000),
    Desenvolvedor("Alice", 4000),
    Vendedor("Bob", 3000)
]

for func in funcionarios:
    bonus = func.calcular_bonus()
    print(f"{func.nome}: R$ {bonus:.2f}")
# Carlos: R$ 1000.00
# Alice: R$ 600.00
# Bob: R$ 300.00
```

---

## 7. Exercícios Práticos

### Exercício 1: Sistema Bancário
Crie classes para:
1. `ContaBancaria` com:
   - Titular, saldo, número da conta
   - Métodos: depositar(), sacar(), transferir()
   - Proteção: saldo não pode ser negativo

2. `ContaPoupanca` (herda de ContaBancaria):
   - Taxa de juros específica
   - Método: aplicar_juros()

### Exercício 2: Biblioteca
Crie classes para:
1. `Livro`:
   - Título, autor, ISBN
   - Atributo "disponivel" (bool)
   - Método: emprestar(), devolver()

2. `Biblioteca`:
   - Lista de livros
   - Métodos: adicionar_livro(), buscar_livro(), emprestar_livro()

### Exercício 3: Hierarquia de Forma
Crie:
1. Classe abstrata `Forma` com método `calcular_area()`
2. Subclasses: `Quadrado`, `Circulo`, `Triangulo`
3. Cada subclasse implementa `calcular_area()` diferentemente

### Exercício 4: Gerenciadore de Tarefas
Crie:
1. `Tarefa`:
   - Descrição, prioridade (1-5), concluída (bool)
   - Método: __str__() para exibição legível

2. `GerenciadorTarefas`:
   - Lista de tarefas
   - Métodos: adicionar(), concluir(), listar_pendentes(), listar_por_prioridade()

---

## 8. Conceitos Avançados

### 8.1 Composição vs Herança

Preferir composição quando apropriado:

```python
# ❌ Herança (pode ser excessiva)
class Carro(Veiculo):
    pass

# ✅ Composição (mais flexível)
class Carro:
    def __init__(self, veiculo):
        self.veiculo = veiculo
    
    def dirigir(self):
        return self.veiculo.dirigir()
```

### 8.2 Protocolos (Typing)

Documentar contratos de tipo:

```python
from typing import Protocol

class Falavel(Protocol):
    """Qualquer objeto que pode falar"""
    def falar(self) -> str:
        ...

class Pessoa:
    def falar(self) -> str:
        return "Olá!"

class Papagaio:
    def falar(self) -> str:
        return "Au!"

def fazer_falar(entidade: Falavel):
    print(entidade.falar())

fazer_falar(Pessoa())    # Funciona
fazer_falar(Papagaio())  # Funciona
```

---

## 9. Pontos-Chave para Lembrar

✅ **Classes** definem templates para objetos  
✅ **__init__** inicializa o objeto  
✅ **self** refere-se à instância atual  
✅ **Herança** permite reutilizar código  
✅ **super()** chama métodos da classe pai  
✅ **Encapsulamento** protege dados internos  
✅ **Polimorfismo** permite código flexível  
✅ **@property** transforma métodos em atributos  
✅ **Composição** é flexível que herança  
✅ **Tipos** melhoram clareza com type hints  

---

## 10. Referências

- [Documentação Python - Classes](https://docs.python.org/3/tutorial/classes.html)
- [Real Python - Object-Oriented Programming (OOP)](https://realpython.com/python3-object-oriented-programming/)
- [Real Python - Inheritance and Composition](https://realpython.com/inheritance-composition-python/)
- [PEP 20 - The Zen of Python](https://www.python.org/dev/peps/pep-0020/)
