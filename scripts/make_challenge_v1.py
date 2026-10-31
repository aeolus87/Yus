"""Author-defined diagnostic suite, frozen before predictions; not human validation."""
import csv
import hashlib
import io
import json
import re
import urllib.request
from pathlib import Path

from yus.benchmark import digest, write_new
from yus.train_linear import canonical

CORE = """Refund_not_showing_up|The shop confirmed my refund twelve days ago, but the returned money still isn't in my balance.
activate_my_card|The new plastic has arrived. What steps enable it for its first purchase?
age_limit|My daughter is fifteen. Is she old enough to open this account herself?
apple_pay_or_google_pay|Can I add this card to the wallet on my Android phone for Google Pay?
atm_support|Which cash-machine networks can I use with this card?
automatic_top_up|Can the app automatically add funds whenever my balance drops below twenty pounds?
balance_not_updated_after_bank_transfer|An incoming bank transfer is marked complete, yet my available balance has not increased.
balance_not_updated_after_cheque_or_cash_deposit|I deposited a cheque and it cleared, but those funds are absent from the account balance.
beneficiary_not_allowed|The app says this beneficiary is not permitted when I try to add the recipient.
cancel_transfer|I submitted a bank transfer by mistake and want to stop it before it completes.
card_about_to_expire|My card's expiry month is next month. How do I arrange its replacement?
card_acceptance|Will merchants in Japan accept this card for purchases?
card_arrival|The promised delivery date passed last week, and my ordered card has never reached me.
card_delivery_estimate|Before ordering, can I choose express shipping so the card reaches me by Thursday?
card_linking|How do I connect the card I already own to my existing app account?
card_not_working|My physical card won't work for any purchase, although I have funds and it is active.
card_payment_fee_charged|My completed shop purchase includes a separate card-payment fee. Why was that fee applied?
card_payment_not_recognised|A purchase at a restaurant I have never visited appears on my card activity.
card_payment_wrong_exchange_rate|A card purchase in euros was converted to pounds using a rate different from the quoted card rate.
card_swallowed|The cash machine kept my plastic card and will not return it.
cash_withdrawal_charge|I withdrew cash and found a separate withdrawal fee. What caused that charge?
cash_withdrawal_not_recognised|There is an ATM withdrawal on my account, but I did not take any cash out.
change_pin|I remember the current card PIN and want to replace it with a different number.
compromised_card|Someone photographed both sides of my card, so its number and security code may be exposed.
contactless_not_working|Chip-and-PIN purchases succeed, but tapping this same card at a terminal never works.
country_support|I live in Argentina. Can residents of my country register for your service?
declined_card_payment|The shop terminal explicitly rejected my card payment even though my balance is sufficient.
declined_cash_withdrawal|The ATM refused my withdrawal request without dispensing any money.
declined_transfer|My outgoing transfer is labelled declined by the bank, not pending or completed.
direct_debit_payment_not_recognised|An unfamiliar company has collected a direct debit from my account without my authorization.
disposable_card_limits|How many payments can one disposable virtual-card number be used for before it changes?
edit_personal_details|I moved home and need to update the postal address in my profile.
exchange_charge|Does exchanging pounds for dollars inside the app carry a conversion fee?
exchange_rate|What rate do you currently use when converting pounds into euros?
exchange_via_app|Where in the application do I exchange my dollar balance for euros?
extra_charge_on_statement|An unexplained additional one-pound verification charge appeared after I linked the card.
failed_transfer|My bank transfer has the status failed. How can I find out what went wrong?
fiat_currency_support|Can I keep balances in both Canadian dollars and Swiss francs in this account?
get_disposable_virtual_card|Where can I create a new single-use virtual card for an online purchase?
get_physical_card|The plastic has arrived but I have no PIN. Is a PIN letter sent separately?
getting_spare_card|Can I obtain a second spare physical card while keeping my current one active?
getting_virtual_card|I would like a reusable virtual card. How do I create one in the app?
lost_or_stolen_card|My wallet was stolen with the bank card inside. What should I do about the missing card?
lost_or_stolen_phone|My phone with the banking application was stolen, but I still have my physical card.
order_physical_card|What is the price for ordering a physical card and having it posted to me?
passcode_forgotten|I cannot remember the passcode that opens the banking app.
pending_card_payment|A purchase is still marked pending several days after I paid the merchant.
pending_cash_withdrawal|The ATM gave me my cash, but that withdrawal remains pending in the activity list.
pending_top_up|The money I added by debit card is stuck with a pending top-up status.
pending_transfer|My outgoing bank transfer is still processing and is listed as pending.
pin_blocked|After three incorrect card PIN attempts, the terminal says the PIN is blocked.
receiving_money|Can my employer send my monthly salary directly into this account?
request_refund|I paid for defective goods and want to ask the merchant for my money back.
reverted_card_payment?|A shop purchase first appeared successful, then the card payment reversed and the money returned to me.
supported_cards_and_currencies|Can I use an American Express card denominated in dollars to top up this account?
terminate_account|Please explain how I permanently close this account and end the service.
top_up_by_bank_transfer_charge|Will you charge a fee when I add money using a transfer from another bank?
top_up_by_card_charge|Why was I charged a fee specifically for adding funds using my debit card?
top_up_by_cash_or_cheque|Can I add money by posting a cheque or depositing physical cash?
top_up_failed|The app says my debit-card top-up failed, and no funds were added.
top_up_limits|What is the largest amount I am allowed to add to my balance in one day?
top_up_reverted|Yesterday's card top-up was reversed and sent back to the funding card.
topping_up_by_card|What steps do I follow to add money using a debit card?
transaction_charged_twice|A single shop purchase has been deducted twice as two completed charges.
transfer_fee_charged|A separate fee was deducted when I sent an outgoing bank transfer.
transfer_into_account|Which account details do I use to move money from my other bank into this account?
transfer_not_received_by_recipient|My outgoing transfer shows completed, but the intended recipient has not received the money.
transfer_timing|How many business days should an international bank transfer normally take?
unable_to_verify_identity|I submitted my ID, but the app rejected the document and identity verification failed.
verify_my_identity|Which identification documents should I upload to complete my identity check?
verify_source_of_funds|You asked me to prove where the money came from. Which source-of-funds documents are acceptable?
verify_top_up|The app wants me to verify the debit card I used to add funds. How do I verify that top-up?
virtual_card_not_working|My reusable virtual card is rejected online even though the physical card works.
visa_or_mastercard|When you issue a new card, is its network Visa or Mastercard?
why_verify_identity|Why do you need my identity documents before I can use the account?
wrong_amount_of_cash_received|I requested eighty pounds from the ATM, but it dispensed only forty.
wrong_exchange_rate_for_cash_withdrawal|My foreign-currency ATM withdrawal was converted using an incorrect exchange rate."""

PAIRS = [
 ("card-state", "The shop payment is still pending and the money has not returned.", "pending_card_payment", "The shop payment reversed and the money has returned.", "reverted_card_payment?"),
 ("unrecognized-channel", "I do not recognize this card purchase at a shop.", "card_payment_not_recognised", "I do not recognize this ATM cash withdrawal.", "cash_withdrawal_not_recognised"),
 ("topup-fee", "I was charged for topping up by debit card.", "top_up_by_card_charge", "I was charged for topping up by bank transfer.", "top_up_by_bank_transfer_charge"),
 ("declined-channel", "My card purchase at the merchant was declined.", "declined_card_payment", "My cash withdrawal at the ATM was declined.", "declined_cash_withdrawal"),
 ("transfer-action", "The transfer is processing, and I want to cancel it.", "cancel_transfer", "The transfer is processing, and I want to know why it is pending.", "pending_transfer"),
 ("refund-stage", "I want to request a refund for my shop purchase.", "request_refund", "The shop issued a refund for my purchase, but it has not arrived.", "Refund_not_showing_up"),
 ("card-lifecycle", "My new card arrived. How do I activate it?", "activate_my_card", "My old card is about to expire. How do I replace it?", "card_about_to_expire"),
 ("pin-action", "I know my PIN and want to change it.", "change_pin", "I entered my PIN incorrectly too often and now it is blocked.", "pin_blocked"),
 ("rate-channel", "The exchange rate applied to my card purchase is wrong.", "card_payment_wrong_exchange_rate", "The exchange rate applied to my ATM cash withdrawal is wrong.", "wrong_exchange_rate_for_cash_withdrawal"),
 ("topup-state", "My card top-up is marked pending.", "pending_top_up", "My card top-up is marked failed.", "top_up_failed"),
 ("transfer-state", "The transfer is pending and has not completed.", "pending_transfer", "The transfer has completed but the recipient has not received it.", "transfer_not_received_by_recipient"),
 ("lost-object", "My phone was stolen; I still have my card.", "lost_or_stolen_phone", "My card was stolen; I still have my phone.", "lost_or_stolen_card"),
]

OOD = [
 "What will the weather be in Oslo this Friday?", "Write a Python function to sort a list.",
 "Give me a recipe for mushroom risotto.", "Translate this greeting into Korean.",
 "Who won the football match yesterday?", "Help me choose a birthday gift for a toddler.",
 "My printer is showing a paper-jam error.", "Explain why the moon has phases.",
 "Can you book a dental cleaning next Tuesday?", "My parcel from a clothing store is missing.",
 "I want to reset the password for my video game account.", "How do I prune my tomato plants?",
 "Summarize the plot of a Shakespeare play.", "Find a train route from Paris to Lyon.",
 "My washing machine leaks during the rinse cycle.", "Write a poem about a lighthouse.",
 "How can I renew my passport at the embassy?", "Recommend exercises for learning the guitar.",
 "Please troubleshoot my home Wi-Fi connection.", "zxqv plmrr ttt 8899 blork",
 "Can I apply for a home mortgage with a thirty-year term?", "I want an unsecured personal loan for a new kitchen.",
 "Do you sell comprehensive car insurance?", "What is my credit score and how can I improve it?",
 "Can I trade individual company shares through this service?", "How do I buy government bonds?",
 "I need advice on preparing my annual income tax return.", "Can I open a pension account for retirement?",
 "What interest rate does your fixed-term savings product pay?", "I want a business overdraft facility.",
 "Do you offer student loans for university tuition?", "Please arrange a branch appointment with a mortgage adviser.",
 "Can you issue a bank guarantee for my rental contract?", "I need an estate-planning consultation about a trust.",
 "What are the rewards points on your premium credit card?", "Do you provide safe-deposit boxes for valuables?",
 "Can I apply for equipment financing for my company?", "How do I purchase travel medical insurance?",
 "I want to open a joint investment brokerage account.", "Can you help refinance my existing mortgage?",
]


def typo(text):
    # Delete one interior character, never an explicit negation word.
    match = next((m for m in re.finditer(r"[A-Za-z]{6,}", text) if m.group().lower() not in {"cannot", "without", "neither"}), None)
    if not match:
        raise ValueError("No safe typo location")
    i = match.start() + 2
    return (text[:i] + text[i+1:]).lower()


def main():
    model = json.loads(Path('benchmarks/models/banking77-linear-v1.json').read_text())
    mapping = dict(line.split('|', 1) for line in CORE.splitlines())
    assert set(mapping) == set(model['classes'])
    rows = []
    for i, (label, text) in enumerate(mapping.items()):
        parent = f'core-{i:02d}'
        rows.append(dict(id=parent, slice='clean', group=parent, text=text, gold=label))
        rows.append(dict(id=parent+'-typo', slice='typo', group=parent, text=typo(text), gold=label))
    for family, a, ga, b, gb in PAIRS:
        for suffix, text, gold in [('a', a, ga), ('b', b, gb)]:
            rows.append(dict(id=f'pair-{family}-{suffix}', slice='contrastive', group=family, text=text, gold=gold))
    for i, text in enumerate(OOD):
        rows.append(dict(id=f'ood-{i:02d}', slice='ood_far' if i < 20 else 'ood_near', group=f'ood-{i:02d}', text=text, gold=None))
    filler = 'The reference note describes a plain square beside a blue circle. ' * 55
    for label in ['lost_or_stolen_phone', 'declined_cash_withdrawal', 'card_payment_not_recognised']:
        for position, text in [('start', mapping[label]+' '+filler), ('middle', filler[:len(filler)//2]+mapping[label]+filler[len(filler)//2:]), ('end', filler+mapping[label])]:
            rows.append(dict(id=f'long-{label}-{position}', slice='long_context', group=label, text=text, gold=label, evidence_position=position))
    source = model['source']
    originals = set()
    hashes = {}
    for name in ['train.csv', 'test.csv']:
        b = urllib.request.urlopen(source+name, timeout=60).read()
        hashes[name] = hashlib.sha256(b).hexdigest()
        originals.update(canonical(r['text']) for r in csv.DictReader(io.StringIO(b.decode())))
    overlaps = [r['id'] for r in rows if canonical(r['text']) in originals]
    if overlaps:
        raise ValueError(f'Fresh-case exact overlap: {overlaps}')
    assert len({r['id'] for r in rows}) == len(rows)
    data = {'schema_version':1, 'name':'Yus provisional reliability challenge v1',
            'label_provenance':'AI-authored and reviewed against taxonomy examples; NOT independently human-reviewed. Provisional diagnostic labels.',
            'model_sha256':digest(model), 'classes':model['classes'], 'cases':rows,
            'source_exact_overlap_count':0, 'source_hashes':hashes,
            'authoring_note':'Author inspected a few training examples to understand misleading class names. Cases were authored before challenge predictions; literal overlap audited, paraphrase independence not guaranteed.',
            'frozen_metrics':['slice accuracy', 'all-77-clean macro accuracy', 'both-correct contrast pairs', 'clean/typo agreement', 'wrong supported predictions at p>=0.9', 'OOD forced-label rate and high-confidence counts', 'hypothetical thresholds 0.5/0.8/0.9/0.95', 'truncation by evidence position'],
            'evaluation_only':True}
    write_new('benchmarks/challenges/reliability-v1.json', data)
    write_new('benchmarks/challenges/reliability-v1-freeze.json', {'dataset_sha256':digest(data), 'model_sha256':digest(model), 'cases':len(rows), 'labels_frozen_before_predictions':True, 'human_reviewed':False})
    print(json.dumps({'dataset_sha256':digest(data),'model_sha256':digest(model),'cases':len(rows),'human_reviewed':False}))


if __name__ == '__main__':
    main()
