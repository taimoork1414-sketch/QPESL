from utils.argparser import parse_arguments


def main():
    args = parse_arguments()
    if args.dataset != "CIFAR10":
        raise SystemExit(
            "This QPESL artifact includes the CIFAR-10/Fashion-MNIST "
            "classification pipeline only."
        )

    from ImageClassification_Task.ic_trainer import ICTrainer

    trainer = ICTrainer(args)
    trainer.fit()
    trainer.inference()


if __name__ == "__main__":
    main()
